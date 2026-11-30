"""Three inspection mission profiles for PX4 SITL + Gazebo (Objective 5).

    pip install mavsdk
    # terminal 1:  cd PX4-Autopilot && make px4_sitl gz_x500_mono_cam
    # terminal 2:  python missions/run_mission.py --profile tower
    #              python missions/run_mission.py --profile bridge
    #              python missions/run_mission.py --profile turbine

Profiles (all relative to a structure placed --north/--east metres from take-off):
  tower    stacked orbits around a lattice tower / pylon at several heights, camera facing in
  bridge   lawn-mower sweep along a bridge deck/underside, constant height, nadir-ish camera
  turbine  vertical up/down scan of a turbine tower + blade at fixed stand-off distance

Every run writes missions/logs/<profile>_<time>.csv with the flown track so you can
plot it in the report next to where defects were found (detections CSV from the ROS node).
"""
import argparse
import asyncio
import csv
import math
import time
from pathlib import Path

from mavsdk import System
from mavsdk.mission import MissionItem, MissionPlan

R_EARTH = 6378137.0


def offset(lat, lon, north, east):
    dlat = north / R_EARTH
    dlon = east / (R_EARTH * math.cos(math.radians(lat)))
    return lat + math.degrees(dlat), lon + math.degrees(dlon)


def tower(cx, cy, radius=12.0, heights=(10, 20, 30), pts=12):
    wps = []
    for h in heights:
        for k in range(pts + 1):
            a = 2 * math.pi * k / pts
            n, e = cx + radius * math.cos(a), cy + radius * math.sin(a)
            yaw = (math.degrees(a) + 180) % 360  # face the tower centre
            wps.append((n, e, h, yaw, -10))
    return wps


def bridge(cx, cy, length=60.0, width=20.0, height=8.0, spacing=5.0):
    wps, n_lines = [], int(width / spacing) + 1
    for i in range(n_lines):
        e = cy - width / 2 + i * spacing
        ends = [cx - length / 2, cx + length / 2]
        for n in (ends if i % 2 == 0 else ends[::-1]):
            wps.append((n, e, height, 0 if i % 2 == 0 else 180, -60))
    return wps


def turbine(cx, cy, standoff=15.0, top=40.0, bottom=8.0, step=4.0, faces=(0, 90, 180, 270)):
    wps = []
    for j, f in enumerate(faces):
        a = math.radians(f)
        n, e = cx + standoff * math.cos(a), cy + standoff * math.sin(a)
        hs = [bottom + i * step for i in range(int((top - bottom) / step) + 1)]
        for h in (hs if j % 2 == 0 else hs[::-1]):
            wps.append((n, e, h, (f + 180) % 360, 0))
    return wps


PROFILES = {"tower": tower, "bridge": bridge, "turbine": turbine}


def item(lat, lon, alt, yaw, pitch, speed):
    kw = dict(latitude_deg=lat, longitude_deg=lon, relative_altitude_m=alt, speed_m_s=speed, is_fly_through=False,
              gimbal_pitch_deg=pitch, gimbal_yaw_deg=float("nan"), camera_action=MissionItem.CameraAction.NONE,
              loiter_time_s=1.0, camera_photo_interval_s=float("nan"), acceptance_radius_m=1.0, yaw_deg=yaw,
              camera_photo_distance_m=float("nan"))
    try:
        return MissionItem(**kw, vehicle_action=MissionItem.VehicleAction.NONE)  # MAVSDK >= 2
    except (TypeError, AttributeError):
        return MissionItem(**kw)


async def main(args):
    drone = System()
    await drone.connect(system_address=args.url)
    print("Waiting for drone ...")
    async for s in drone.core.connection_state():
        if s.is_connected:
            break
    async for h in drone.telemetry.health():
        if h.is_global_position_ok and h.is_home_position_ok:
            break
    async for home in drone.telemetry.home():
        lat0, lon0 = home.latitude_deg, home.longitude_deg
        break

    wps = PROFILES[args.profile](args.north, args.east)
    items = [item(*offset(lat0, lon0, n, e), h, yaw, pitch, args.speed) for n, e, h, yaw, pitch in wps]
    print(f"{args.profile}: {len(items)} waypoints")
    await drone.mission.set_return_to_launch_after_mission(True)
    await drone.mission.upload_mission(MissionPlan(items))
    await drone.action.arm()
    t0 = time.time()
    await drone.mission.start_mission()

    log = Path(__file__).parent / "logs"; log.mkdir(exist_ok=True)
    f = open(log / f"{args.profile}_{time.strftime('%Y%m%d_%H%M%S')}.csv", "w", newline="")
    w = csv.writer(f); w.writerow(["t", "lat", "lon", "rel_alt", "progress"])

    async def track():
        async for p in drone.telemetry.position():
            w.writerow([f"{time.time() - t0:.2f}", p.latitude_deg, p.longitude_deg, p.relative_altitude_m, progress[0]])
            await asyncio.sleep(0.2)

    progress = [0]
    tracker = asyncio.ensure_future(track())
    async for mp in drone.mission.mission_progress():
        progress[0] = mp.current
        print(f"  waypoint {mp.current}/{mp.total}")
        if mp.current == mp.total:
            break
    async for in_air in drone.telemetry.in_air():
        if not in_air:
            break
    tracker.cancel(); f.close()
    print(f"Mission '{args.profile}' complete in {time.time() - t0:.0f} s — log: {f.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=PROFILES, required=True)
    ap.add_argument("--north", type=float, default=25.0, help="structure position from take-off (m)")
    ap.add_argument("--east", type=float, default=0.0)
    ap.add_argument("--speed", type=float, default=2.0, help="slow = less motion blur; report this")
    ap.add_argument("--url", default="udp://:14540")
    asyncio.run(main(ap.parse_args()))
