"""IK 결과 시간 재조정 (time-scaling): 관절각 경로 q 는 그대로 두고 시간축만 늘려 관절 속도 한계 안으로 넣는다.

왜: 시연 영상 속도 그대로 재생하면 관절 속도 한계를 넘는 구간이 A·B·C 모두 약 45% (5-2 정의서 2.5).
    에피소드 전체를 한 배율로 느리게 하면 가장 빠른 구간에 맞춰 5~7배 길어진다 (metrics/episode_success.md 5절).
방식 (구간별 감속, A·B·C 에 똑같이 적용, 알고리즘 결과 q 는 바꾸지 않음):
  1) 이웃 프레임 구간 i 마다 필요한 시간  need_i = max_j |Δq_ij| / (vel_frac × vmax_j)
     속도 배율 s_i = min(1, Δt_i / need_i)        (1 = 영상 속도 그대로, 0.2 = 5배 느리게. 영상보다 빠르게는 안 함)
  2) 배율이 갑자기 바뀌지 않게, 새 시간 1초당 배율 변화를 ratio_rate 이하로 제한 (배율을 낮추기만 함 → 속도 한계는 그대로 지켜짐)
       s_i ≤ s_{i−1} + ratio_rate × τ_{i−1},  s_i ≤ s_{i+1} + ratio_rate × τ_{i+1}   (τ = Δt / s, 새 구간 길이)
     앞뒤로 번갈아 바뀌지 않을 때까지 반복. ratio_rate 0 이하면 제한 없음 (구간마다 필요한 만큼만)
  3) 새 시각 t'_k = t_0 + Σ τ. 그 시각들 위에서 관절별 선형 보간으로 원래 fps 의 고른 시각에 다시 뽑음 (q_resampled)
     선형 보간이라 다시 뽑은 궤적의 속도도 한계 안 (구간 속도의 가중 평균)
한계: 가속도·저크 한계는 넣지 않음 (IK 결과의 해 바뀜 튐은 가속도로 보면 매우 큼 → 가속도까지 넣으면 그 프레임에서 멈춰야 함).
      저크 RMS 는 재조정 전·후를 같이 보고.

출력:
  <out>/<알고리즘>/<ID>.npz   ts_scaled (T,) 원래 프레임의 새 시각 s / ratio (T−1,) 구간 속도 배율 /
                               ts_resampled (T',) · q_resampled (T',7) 원래 fps 로 다시 뽑은 궤적 / info (JSON)
  <out>/time_scale_summary.csv  에피소드 × 알고리즘: 길이(원래·새), 늘어난 배율, 한 배율로 할 때 필요한 배율,
                                 속도 한계 초과율·저크 RMS (5-2 정의서 2.4·2.5 와 같은 계산, 전·후)
실행 (서버, 레포 루트에서 source ~/use_robot.sh 후. CPU 만 씀):
  python retarget/time_scale.py --retarget ~/out/hyojeong/retarget/v1_3 --episodes ~/out/seohyeon/episodes_v4 \\
      --out ~/out/본인이름/time_scale
  시험: --ids "T1_E00*" / 제한 비교: --ratio-rate 0 (제한 없음), 1, 2(기본), 4
"""
import argparse
import csv
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# 레포 밖(예: ~/out/본인이름/)에 복사해 시험할 때는 ~/project/metrics 를 쓴다 (run_all.py 의 ROBOT_DIR 과 같은 방식)
METRICS_DIR = HERE.parent / "metrics" if (HERE.parent / "metrics" / "metrics.py").exists() else Path("~/project/metrics").expanduser()
sys.path.insert(0, str(METRICS_DIR))
import metrics as M  # noqa: E402  5-2 지표 계산 (load_limits, read_ts, jerk_rms, velocity_limit_exceed_rate)

ALGOS = ("A_DLS", "B_mink", "C_eaik")
DEFAULT = {"vel_frac": 0.98, "ratio_rate": 2.0}
COLS = ["episode_id", "algo", "frames", "dur_s", "dur_scaled_s", "stretch", "uniform_stretch", "ratio_min",
        "slow_frac", "vel_exceed_before", "vel_exceed_after", "jerk_before", "jerk_after", "vel_peak_after"]


def speed_ratio(q, ts, vmax, vel_frac=DEFAULT["vel_frac"], ratio_rate=DEFAULT["ratio_rate"], max_pass=200):
    """구간마다 속도 배율 s (T−1,) ∈ (0, 1]. 반환 (s, s_raw) — s_raw 는 2) 제한 전."""
    dt = np.diff(ts)
    if np.any(dt <= 0):
        raise ValueError("타임스탬프가 늘어나지 않음")
    need = (np.abs(np.diff(q, axis=0)) / (vel_frac * vmax)).max(axis=1)       # 구간마다 필요한 최소 시간 (s)
    s_raw = np.where(need > 0, np.minimum(1.0, dt / np.maximum(need, 1e-300)), 1.0)
    s = s_raw.copy()
    if ratio_rate > 0 and len(s) > 1:
        for _ in range(max_pass):
            before = s.copy()
            for i in range(1, len(s)):                                       # 앞으로: 빨라지는 쪽 제한
                s[i] = min(s[i], s[i - 1] + ratio_rate * dt[i - 1] / s[i - 1])
            for i in range(len(s) - 2, -1, -1):                              # 뒤로: 느려지는 쪽 제한
                s[i] = min(s[i], s[i + 1] + ratio_rate * dt[i + 1] / s[i + 1])
            if np.max(before - s) < 1e-12:
                break
    return s, s_raw


def retime(q, ts, vmax, vel_frac=DEFAULT["vel_frac"], ratio_rate=DEFAULT["ratio_rate"]):
    """반환 dict: ts_scaled (T,), ratio (T−1,), ratio_raw, ts_resampled (T',), q_resampled (T',7)."""
    q, ts = np.asarray(q, float), np.asarray(ts, float)
    s, s_raw = speed_ratio(q, ts, vmax, vel_frac, ratio_rate)
    ts_new = ts[0] + np.concatenate([[0.0], np.cumsum(np.diff(ts) / s)])
    step = float(np.median(np.diff(ts)))
    n = int(np.floor((ts_new[-1] - ts_new[0]) / step + 1e-9)) + 1
    t_res = ts_new[0] + step * np.arange(n)
    if t_res[-1] < ts_new[-1] - 1e-9:                                        # 마지막 자세까지 포함
        t_res = np.append(t_res, t_res[-1] + step)
    q_res = np.stack([np.interp(t_res, ts_new, q[:, j]) for j in range(q.shape[1])], axis=1)
    return {"ts_scaled": ts_new, "ratio": s, "ratio_raw": s_raw, "ts_resampled": t_res, "q_resampled": q_res}


def episode_row(eid, algo, q, ts, r, vmax):
    """요약 한 줄. 속도 한계 초과율·저크는 5-2 와 같은 함수로 (30 Hz 로 맞춰 계산)."""
    dur, dur_new = ts[-1] - ts[0], r["ts_scaled"][-1] - r["ts_scaled"][0]
    step = r["ts_resampled"][1] - r["ts_resampled"][0] if len(r["ts_resampled"]) > 1 else np.nan
    v_peak = (np.abs(np.diff(r["q_resampled"], axis=0)) / step / vmax).max() if len(r["q_resampled"]) > 1 else 0.0
    return {"episode_id": eid, "algo": algo, "frames": len(q), "dur_s": round(dur, 3), "dur_scaled_s": round(dur_new, 3),
            "stretch": round(dur_new / dur, 3) if dur > 0 else np.nan,
            "uniform_stretch": round(1.0 / r["ratio_raw"].min(), 3),         # 에피소드 전체를 한 배율로 늦출 때
            "ratio_min": round(float(r["ratio"].min()), 4),
            "slow_frac": round(float((r["ratio"] < 1.0).mean()), 4),        # 느리게 한 구간 비율
            "vel_exceed_before": round(M.velocity_limit_exceed_rate(q, ts, vmax), 4),
            "vel_exceed_after": round(M.velocity_limit_exceed_rate(r["q_resampled"], r["ts_resampled"], vmax), 4),
            "jerk_before": round(M.jerk_rms(q, ts)[0], 1),
            "jerk_after": round(M.jerk_rms(r["q_resampled"], r["ts_resampled"])[0], 1),
            "vel_peak_after": round(float(v_peak), 4)}                       # 다시 뽑은 궤적 최대 |v|/vmax (≤ vel_frac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retarget", required=True, help="리타게팅 결과 폴더 (<알고리즘>/<ID>.npz)")
    ap.add_argument("--episodes", required=True, help="3번 episodes 폴더 (<ID>/exo_ts.csv)")
    ap.add_argument("--out", required=True, help="결과 폴더 (~/project 밖)")
    ap.add_argument("--algos", nargs="+", default=list(ALGOS), choices=ALGOS)
    ap.add_argument("--ids", nargs="*", help='에피소드 ID 패턴 (예: "T1_*")')
    ap.add_argument("--vel-frac", type=float, default=DEFAULT["vel_frac"], help="속도 한계의 이 비율까지 (기본 0.98)")
    ap.add_argument("--ratio-rate", type=float, default=DEFAULT["ratio_rate"],
                    help="새 시간 1초당 속도 배율 변화 상한 (기본 2.0, 0 이하 = 제한 없음)")
    ap.add_argument("--no-npz", action="store_true", help="요약 csv 만 (설정 비교용)")
    a = ap.parse_args()

    _, _, vmax = M.load_limits()
    root, ep_root, out = Path(a.retarget).expanduser(), Path(a.episodes).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for algo in a.algos:
        files = sorted((root / algo).glob("*.npz"))
        if a.ids:
            files = [f for f in files if any(fnmatch.fnmatch(f.stem, p) for p in a.ids)]
        for f in files:
            eid = f.stem
            q = np.load(f)["q"]
            ts = M.read_ts(ep_root / eid / "exo_ts.csv")
            if len(ts) != len(q):
                print(f"건너뜀 {algo} {eid}: exo_ts {len(ts)} ≠ q {len(q)}")
                continue
            r = retime(q, ts, vmax, a.vel_frac, a.ratio_rate)
            rows.append(episode_row(eid, algo, q, ts, r, vmax))
            if not a.no_npz:
                p = out / algo / f"{eid}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez(p, ts_scaled=r["ts_scaled"], ratio=r["ratio"], ts_resampled=r["ts_resampled"],
                         q_resampled=r["q_resampled"],
                         info=json.dumps({"source": str(f), "vel_frac": a.vel_frac, "ratio_rate": a.ratio_rate}))
    path = out / "time_scale_summary.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    print(f"vel_frac {a.vel_frac}  ratio_rate {a.ratio_rate}  ({len(rows)}개)")
    print(f"{'':7s} {'늘어난 배율 중앙/95%':>20s} {'한 배율이면 중앙':>14s} {'속도 초과 전→후 %':>18s} {'저크 전→후 중앙':>18s}")
    for algo in a.algos:
        R = [r for r in rows if r["algo"] == algo]
        if not R:
            continue
        g = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
        print(f"{algo:7s} {np.median(g('stretch')):9.2f} / {np.percentile(g('stretch'), 95):5.2f}"
              f" {np.median(g('uniform_stretch')):16.2f}"
              f" {100 * g('vel_exceed_before').mean():10.1f} → {100 * g('vel_exceed_after').mean():4.1f}"
              f" {np.nanmedian(g('jerk_before')):10.0f} → {np.nanmedian(g('jerk_after')):5.0f}")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
