"""Three representative inspection mission profiles for AirSim (Objective 5).

  python simulation/airsim_missions.py linear    --length 120          # power-line corridor pass
  python simulation/airsim_missions.py orbit     --radius 15 --levels 3 # tower / wind-turbine orbit
  python simulation/airsim_missions.py lawnmower --width 40 --height 20 # bridge deck / flat surface scan

Coordinates are AirSim NED (z NEGATIVE = up). Each run writes simulation/logs/<profile>_<time>.json
(waypoints reached, collisions, duration) -> evidence of "stable autonomous operation".
Run the ROS 2 inspection node in another terminal while a mission flies.

Optional dataset capture (synthetic data for Phase 2):  add  --record data/raw/airsim/images
(you must then label/inject defects yourself - see README).
"""
import argparse
import json
import math
import time
from pathlib import Path

import airsim


def waypoints_linear(length, altitude, offset, step=10.0):
    n = int(length // step) + 1
    return [(i * step, offset, -altitude, 0.0) for i in range(n)]            # yaw 0 -> camera faces +x


def waypoints_orbit(radius, altitude, levels, points=16, climb=5.0):
    wps = []
    for lv in range(levels):
        z = -(altitude + lv * climb)
        for k in range(points + 1):
            a = 2 * math.pi * k / points
            x, y = radius * math.cos(a), radius * math.sin(a)
            yaw = math.degrees(math.atan2(-y, -x))                           # always look at the centre
            wps.append((x, y, z, yaw))
    return wps


def waypoints_lawnmower(width, height, altitude, spacing=5.0):
    wps, rows = [], int(height // spacing) + 1
    for r in range(rows):
        xs = (0.0, width) if r % 2 == 0 else (width, 0.0)
        for x in xs:
            wps.append((x, r * spacing, -altitude, 90.0))
    return wps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=["linear", "orbit", "lawnmower"])
    ap.add_argument("--altitude", type=float, default=10.0)
    ap.add_argument("--speed", type=float, default=2.0, help="m/s - keep low to limit motion blur")
    ap.add_argument("--length", type=float, default=120.0)
    ap.add_argument("--offset", type=float, default=8.0)
    ap.add_argument("--radius", type=float, default=15.0)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--width", type=float, default=40.0)
    ap.add_argument("--height", type=float, default=20.0)
    ap.add_argument("--record", default=None, help="folder to save camera frames while flying")
    ap.add_argument("--time-of-day", default=None, help='e.g. "2026-06-21 17:00:00" (varies lighting)')
    ap.add_argument("--rain", type=float, default=0.0)
    args = ap.parse_args()

    c = airsim.MultirotorClient(); c.confirmConnection(); c.enableApiControl(True); c.armDisarm(True)
    if args.time_of_day:
        c.simSetTimeOfDay(True, start_datetime=args.time_of_day, celestial_clock_speed=1)
    if args.rain > 0:
        c.simEnableWeather(True); c.simSetWeatherParameters(airsim.WeatherParameter.Rain, args.rain)
    if args.profile == "lawnmower":                                          # camera looks straight down
        c.simSetCameraPose("front_center", airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                       airsim.to_quaternion(-math.pi / 2, 0, 0)))

    wps = {"linear": lambda: waypoints_linear(args.length, args.altitude, args.offset),
           "orbit": lambda: waypoints_orbit(args.radius, args.altitude, args.levels),
           "lawnmower": lambda: waypoints_lawnmower(args.width, args.height, args.altitude)}[args.profile]()
    rec = Path(args.record) if args.record else None
    if rec:
        rec.mkdir(parents=True, exist_ok=True)

    log = {"profile": args.profile, "n_waypoints": len(wps), "reached": 0, "collisions": 0, "args": vars(args)}
    t0 = time.time()
    c.takeoffAsync().join()
    try:
        for i, (x, y, z, yaw) in enumerate(wps):
            c.moveToPositionAsync(x, y, z, args.speed, yaw_mode=airsim.YawMode(False, yaw),
                                  drivetrain=airsim.DrivetrainType.MaxDegreeOfFreedom).join()
            log["reached"] += 1
            if c.simGetCollisionInfo().has_collided:
                log["collisions"] += 1
                print(f"collision at waypoint {i}")
            if rec:
                r = c.simGetImages([airsim.ImageRequest("front_center", airsim.ImageType.Scene)])[0]
                airsim.write_file(str(rec / f"{args.profile}_{i:04d}.png"), r.image_data_uint8)
            print(f"waypoint {i + 1}/{len(wps)}", end="\r")
    finally:
        c.goHomeAsync().join(); c.landAsync().join(); c.armDisarm(False); c.enableApiControl(False)
    log["duration_s"] = round(time.time() - t0, 1)
    log["completed"] = log["reached"] == len(wps)
    Path("simulation/logs").mkdir(parents=True, exist_ok=True)
    out = Path("simulation/logs") / f"{args.profile}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(log, indent=2))
    print(f"\n{json.dumps(log, indent=2)}")


if __name__ == "__main__":
    main()
