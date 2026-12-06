""" Add a light curve (e.g. the DFN RadCam radiometer) as a new station to a trajectory pickle, and write the
.camera file that tells DynestyMetSim.py which station to use for the luminosity and which for the lag.

The light curve csv has the columns time (s, same reference time as the trajectory), height (km) and absolute
magnitude, with '#' comment lines, e.g. DN250711_02_RadCam_light_curve_filtered_short.csv:
    # Station: RADCAM,,
    # Time (s), Height (km), Abs Magnitude
    0.193245,81.248,-7.171

The original pickle is not modified: the new pickle and the .camera file are written in a new folder.

Example (20250711 Australian fireball, RadCam for the luminosity, DFNEXT040 and DFNEXT051 for the lag):
    python makeLightCurvePickle.py "...\\ablation_modelling\\20250711_130309_trajectory.pickle"
        "...\\ablation_modelling\\DN250711_02_RadCam_light_curve_filtered_short_binned-0.02s.csv"
        --station_id RadCam --P_0m 1210 --lag_stations DFNEXT040,DFNEXT051
    python DynestyMetSim.py "...\\ablation_modelling\\20250711_130309_trajectory_RadCam"
"""

import argparse
import copy
import os

import numpy as np

from wmpl.Utils.Pickling import loadPickle, savePickle


def loadLightCurveCSV(csv_path):
    """ Return time (s), height (m) and absolute magnitude arrays sorted by time. """
    data = np.loadtxt(csv_path, delimiter=',', comments='#', usecols=(0, 1, 2), ndmin=2)
    data = data[np.all(np.isfinite(data), axis=1)]
    data = data[np.argsort(data[:, 0])]
    return data[:, 0], data[:, 1]*1000, data[:, 2]


def lightCurveObservation(traj, time_data, height, abs_mag, station_id):
    """ New observation for the trajectory with the light curve, made from a copy of an existing one so it has
    every attribute DynestyMetSim reads. The arrays have the light curve length: per-point arrays with no
    meaning for a light curve are NaN, the lag related ones are interpolated in height from the other stations
    (placeholders, the station is only used for the luminosity). """
    template = traj.observations[0]
    n_old = len(template.time_data)
    obs = copy.deepcopy(template)
    n = len(time_data)

    for key, value in list(obs.__dict__.items()):
        if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n_old:
            obs.__dict__[key] = np.full((n,) + value.shape[1:], np.nan)

    # height -> length/velocity of the other stations (sorted by height for the interpolation)
    all_ht = np.concatenate([o.model_ht for o in traj.observations])
    order = np.argsort(all_ht)
    def fromOtherStations(attr):
        values = np.concatenate([np.asarray(getattr(o, attr), dtype=float) for o in traj.observations])
        return np.interp(height, all_ht[order], values[order])

    obs.station_id = station_id
    obs.time_data = np.asarray(time_data, dtype=float)
    obs.JD_data = traj.jdt_ref + obs.time_data/86400.0
    obs.model_ht = np.asarray(height, dtype=float)
    obs.meas_ht = obs.model_ht.copy()
    obs.absolute_magnitudes = np.asarray(abs_mag, dtype=float)
    # apparent magnitude at the 100 km range of the absolute magnitude
    obs.magnitudes = obs.absolute_magnitudes.copy()
    obs.meas_range = np.full(n, 100000.0)
    obs.model_range = obs.meas_range.copy()
    obs.ignore_list = np.zeros(n, dtype=np.uint8)
    obs.state_vect_dist = fromOtherStations('state_vect_dist')
    obs.length = fromOtherStations('length')
    obs.velocities = fromOtherStations('velocities')
    obs.velocities_prev_point = obs.velocities.copy()
    obs.lag = np.zeros(n)
    obs.v_init = traj.orbit.v_init
    obs.kmeas = n
    obs.rbeg_ele, obs.rend_ele = float(np.max(height)), float(np.min(height))
    obs.htmin_ele = obs.rend_ele
    obs.rbeg_jd, obs.rend_jd = float(obs.JD_data[0]), float(obs.JD_data[-1])
    obs.excluded_time = None
    obs.excluded_indx_range = []
    obs.ignore_station = False
    obs.comment = f'{{"light_curve":"{station_id}"}}'
    return obs


def writeCameraFile(path, lum_station, P_0m, fps, lag_stations, other_stations):
    lines = ["# Camera file (see readCameraFile in DynestyMetSim.py), stations not listed are not used", ""]
    lines += [f"ID = {lum_station}"]
    if P_0m is not None:
        lines += [f"P_0m = {P_0m}"]
    lines += [f"fps = {fps:g}", "data = lum", ""]
    if lag_stations:
        lines += [f"ID = {','.join(lag_stations)}", "data = lag", ""]
    if other_stations:
        lines += [f"ID = {','.join(other_stations)}", "data = none", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Add a light curve csv as a new station to a trajectory pickle "
                                     "and write the .camera file for DynestyMetSim.py.")
    parser.add_argument('--pickle', default=r"C:\Users\maxiv\Documents\UWO\Papers\0.7-)Fireballs-Dynesty\20250711_fireball_australia\TestMerge\20250711_130309_trajectory.pickle", help="Trajectory pickle.")
    parser.add_argument('--csv', default=r"C:\Users\maxiv\Documents\UWO\Papers\0.7-)Fireballs-Dynesty\20250711_fireball_australia\TestMerge\DN250711_02_RadCam_light_curve_filtered_short_binned-0.02s.csv", help="Light curve csv: time (s), height (km), absolute magnitude.")
    parser.add_argument('--station_id', default="RadCam", help="Station ID of the light curve (default RadCam).")
    parser.add_argument('--P_0m', type=float, default=None,
                        help="P_0m [W] of the light curve for the .camera file (e.g. 1210 for the DFN RadCam). "
                        "If not given it is left out of the .camera file and DynestyMetSim uses its default.")
    parser.add_argument('--fps', type=float, default=None,
                        help="fps of the light curve, default 1/median time step of the csv (500 raw, 50 for 0.02 s bins).")
    parser.add_argument('--lag_stations', default="",
                        help="Comma separated stations used for the lag, e.g. DFNEXT040,DFNEXT051. Empty: no lag fitted.")
    parser.add_argument('--time_shift', type=float, default=0.0,
                        help="Seconds added to the csv times (default 0, the csv time is relative to the trajectory reference time).")
    parser.add_argument('--output_dir', default="",
                        help="Output folder, default <pickle folder>/<pickle name>_<station_id>.")
    parser.add_argument('--no_camera', action="store_true", help="Do not write the .camera file.")

    args = parser.parse_args()

    traj = loadPickle(*os.path.split(os.path.abspath(args.pickle)))
    stations = [obs.station_id for obs in traj.observations]
    if args.station_id in stations:
        raise ValueError(f"Station {args.station_id} is already in the pickle: {stations}")
    lag_stations = [s.strip() for s in args.lag_stations.split(',') if s.strip()]
    missing = [s for s in lag_stations if s not in stations]
    if missing:
        raise ValueError(f"Lag stations {missing} not in the pickle stations {stations}")

    time_data, height, abs_mag = loadLightCurveCSV(args.csv)
    time_data = time_data + args.time_shift
    fps = args.fps if args.fps else float(np.round(1/np.median(np.diff(time_data))))
    print(f"Light curve {os.path.basename(args.csv)}: {len(time_data)} points, {height.max()/1000:.3f}-{height.min()/1000:.3f} km, "
          f"{abs_mag.min():.2f} to {abs_mag.max():.2f} mag, fps {fps:g}")

    # time base check: time of the csv heights on the other stations vs the csv time
    all_ht = np.concatenate([o.model_ht for o in traj.observations])
    all_t = np.concatenate([o.time_data for o in traj.observations])
    order = np.argsort(all_ht)
    in_range = (height >= all_ht.min()) & (height <= all_ht.max())
    if np.any(in_range):
        offset = np.median(np.interp(height[in_range], all_ht[order], all_t[order]) - time_data[in_range])
        print(f"Median time offset (trajectory time at the csv heights - csv time): {offset:.4f} s "
              f"({offset*fps:.2f} frames), use --time_shift to correct it if needed")

    new_traj = copy.deepcopy(traj)
    new_traj.observations.append(lightCurveObservation(traj, time_data, height, abs_mag, args.station_id))

    pickle_stem = os.path.splitext(os.path.basename(args.pickle))[0]
    out_dir = args.output_dir or os.path.join(os.path.dirname(os.path.abspath(args.pickle)), f"{pickle_stem}_{args.station_id}")
    os.makedirs(out_dir, exist_ok=True)
    out_name = f"{pickle_stem}_{args.station_id}.pickle"
    if os.path.abspath(os.path.join(out_dir, out_name)) == os.path.abspath(args.pickle):
        raise ValueError("The output would overwrite the input pickle")
    savePickle(new_traj, out_dir, out_name)
    print("Pickle written:", os.path.join(out_dir, out_name))

    if not args.no_camera:
        others = [s for s in stations if s not in lag_stations]
        camera_path = os.path.join(out_dir, f"{pickle_stem}_{args.station_id}.camera")
        writeCameraFile(camera_path, args.station_id, args.P_0m, fps, lag_stations, others)
        print("Camera file written:", camera_path)
        print(open(camera_path).read())


if __name__ == "__main__":
    main()
