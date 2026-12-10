"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    dt = float(dt)
    return np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    dt = float(dt)
    q = float(sigma_a) ** 2
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    return q * np.array(
        [
            [dt4 / 4.0, 0.0, dt3 / 2.0, 0.0],
            [0.0, dt4 / 4.0, 0.0, dt3 / 2.0],
            [dt3 / 2.0, 0.0, dt2, 0.0],
            [0.0, dt3 / 2.0, 0.0, dt2],
        ],
        dtype=float,
    )
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    x, y, vx, vy = [float(v) for v in x4]
    ex, ey, eyaw, evx, evy = [float(v) for v in ego]
    dx = x - ex
    dy = y - ey
    r = math.hypot(dx, dy)
    b = float(wrap_angle(math.atan2(dy, dx) - eyaw))
    if m == 2:
        return np.array([r, b], dtype=float)
    dvx = vx - evx
    dvy = vy - evy
    rr = (dx * dvx + dy * dvy) / max(r, 1e-9)
    return np.array([r, b, rr][:m], dtype=float)
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    x, y, vx, vy = [float(v) for v in x4]
    ex, ey, _eyaw, evx, evy = [float(v) for v in ego]
    dx = x - ex
    dy = y - ey
    r2 = max(dx * dx + dy * dy, 1e-12)
    r = math.sqrt(r2)
    H = np.zeros((3, 4), dtype=float)
    H[0, 0] = dx / r
    H[0, 1] = dy / r
    H[1, 0] = -dy / r2
    H[1, 1] = dx / r2
    if m >= 3:
        dvx = vx - evx
        dvy = vy - evy
        r3 = r2 * r
        cross = dy * dvx - dx * dvy
        H[2, 0] = dy * cross / r3
        H[2, 1] = -dx * cross / r3
        H[2, 2] = dx / r
        H[2, 3] = dy / r
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    z_hat = np.asarray(z_hat, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)
    nu = (z - z_hat).astype(float, copy=True)
    if angle_index is not None and 0 <= angle_index < len(nu):
        nu[angle_index] = float(wrap_angle(nu[angle_index]))
    S = H @ P @ H.T + R
    K = np.linalg.solve(S.T, H @ P.T).T
    x_new = x + K @ nu
    I_KH = np.eye(len(x), dtype=float) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    arr = np.asarray(nis, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    lo = float(chi2_ppf(alpha / 2.0, dof))
    hi = float(chi2_ppf(1.0 - alpha / 2.0, dof))
    n = int(len(arr))
    if n == 0:
        return {
            "mean": float("nan"),
            "mean_per_dof": float("nan"),
            "lo": lo,
            "hi": hi,
            "frac_inside": float("nan"),
            "n": 0,
        }
    mean = float(np.mean(arr))
    return {
        "mean": mean,
        "mean_per_dof": float(mean / dof),
        "lo": lo,
        "hi": hi,
        "frac_inside": float(np.mean((arr >= lo) & (arr <= hi))),
        "n": n,
    }
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, dtype=float).ravel()
    e = e[np.isfinite(e)]
    n = len(e)
    rho = np.zeros(max_lag, dtype=float)
    if n > 1:
        e = e - float(np.mean(e))
        denom = float(np.dot(e, e))
        if denom > 0.0:
            for k in range(1, max_lag + 1):
                if k < n:
                    rho[k - 1] = float(np.dot(e[:-k], e[k:]) / denom)
    bound = 1.96 / math.sqrt(n) if n > 0 else float("inf")
    n_outside = int(np.sum(np.abs(rho) > bound))
    white = bool(n_outside < math.ceil(0.2 * max_lag))
    return {"rho": rho, "bound": float(bound), "n_outside": n_outside, "white": white}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, dtype=float)
    nt, nm = cost.shape
    if nt == 0 or nm == 0:
        return [], list(range(nt)), list(range(nm))
    valid = np.isfinite(cost) & (cost <= gate)
    if not np.any(valid):
        return [], list(range(nt)), list(range(nm))
    big = max(float(gate) if np.isfinite(gate) else 1e3, 1.0) * 1e4 + 1e6
    C = np.where(valid, cost, big)
    row_ind, col_ind = hungarian_numpy(C)
    pairs = []
    matched_t = set()
    matched_m = set()
    for i, j in zip(row_ind, col_ind):
        i, j = int(i), int(j)
        if valid[i, j]:
            pairs.append((i, j))
            matched_t.add(i)
            matched_m.add(j)
    unmatched_t = [i for i in range(nt) if i not in matched_t]
    unmatched_m = [j for j in range(nm) if j not in matched_m]
    return pairs, unmatched_t, unmatched_m
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    if taus is None:
        taus = np.round(np.arange(0.0, 0.601, 0.05), 6)
    else:
        taus = np.asarray(taus, dtype=float)
    scores = np.empty(len(taus), dtype=float)
    for k, tau in enumerate(taus):
        vals = np.asarray(run(float(tau)), dtype=float).ravel()
        vals = vals[np.isfinite(vals)]
        scores[k] = float(np.median(vals)) if len(vals) else float("inf")
    idx = int(np.argmin(scores))
    tau_hat = float(taus[idx])
    if 0 < idx < len(taus) - 1 and np.all(np.isfinite(scores[idx - 1 : idx + 2])):
        t_sub = taus[idx - 1 : idx + 2]
        y_sub = scores[idx - 1 : idx + 2]
        a, b, _c = np.polyfit(t_sub, y_sub, 2)
        if a > 1e-12:
            vertex = -b / (2.0 * a)
            if t_sub[0] <= vertex <= t_sub[2]:
                tau_hat = float(vertex)
    return {"tau": tau_hat, "taus": taus, "score": scores}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    t = np.asarray(times, dtype=float)
    x, y, vx, vy = [float(v) for v in x4]
    return np.stack([x + vx * t, y + vy * t], axis=1)
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    v = np.asarray(vel_hist, dtype=float)
    if v.ndim != 2 or v.shape[1] < 2 or dt <= 0:
        return 0.0
    steps = int(round(window / dt))
    if steps <= 0 or len(v) <= steps:
        return 0.0
    v0 = v[-1 - steps]
    v1 = v[-1]
    if math.hypot(float(v0[0]), float(v0[1])) < 1.0 or math.hypot(float(v1[0]), float(v1[1])) < 1.0:
        return 0.0
    a0 = math.atan2(float(v0[1]), float(v0[0]))
    a1 = math.atan2(float(v1[1]), float(v1[0]))
    return float(wrap_angle(a1 - a0) / (steps * dt))
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    t_arr = np.asarray(times, dtype=float)
    x, y, vx, vy = [float(v) for v in x4]
    v = math.hypot(vx, vy)
    if abs(omega) < 1e-12 or v < 1e-12:
        return predict_cv(x4, t_arr)
    yaw0 = math.atan2(vy, vx)
    order = np.argsort(t_arr)
    out = np.zeros((len(t_arr), 2), dtype=float)
    px, py = x, y
    t_prev = 0.0
    for idx in order:
        t_cur = float(t_arr[idx])
        dt_seg = t_cur - t_prev
        if dt_seg > 0.0:
            n_sub = max(1, int(math.ceil(dt_seg / 0.05 - 1e-9)))
            ds = dt_seg / n_sub
            for k in range(n_sub):
                tm = t_prev + (k + 0.5) * ds
                if math.isinf(tau):
                    yaw = yaw0 + omega * tm
                else:
                    yaw = yaw0 + omega * tau * (1.0 - math.exp(-tm / tau))
                px += v * math.cos(yaw) * ds
                py += v * math.sin(yaw) * ds
        out[idx, 0] = px
        out[idx, 1] = py
        t_prev = t_cur
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    t = np.asarray(times, dtype=float)
    x, y, vx, vy = [float(v) for v in x4]
    s0, d0, ryaw = road.project(x, y)
    s0, d0, ryaw = float(s0), float(d0), float(ryaw)
    c, s = math.cos(ryaw), math.sin(ryaw)
    vs = c * vx + s * vy
    vd = -s * vx + c * vy
    lane = int(road.lane_index(d0))

    def _traj(d_target: float, T: float) -> np.ndarray:
        u = np.minimum(t / T, 1.0)
        sm = (u ** 3) * (10.0 - 15.0 * u + 6.0 * (u ** 2))
        s_t = s0 + vs * t
        d_t = d0 + (d_target - d0) * sm
        wx, wy, _ = road.to_xy(s_t, d_t)
        return np.stack([wx, wy], axis=1)

    m0 = _traj(float(road.lane_d(lane)), 2.0)
    modes = np.zeros((3, len(t), 2), dtype=float)
    modes[0] = m0

    valid = [True, lane + 1 < road.lanes, lane - 1 >= 0]
    modes[1] = _traj(float(road.lane_d(lane + 1)), t_change) if valid[1] else m0.copy()
    modes[2] = _traj(float(road.lane_d(lane - 1)), t_change) if valid[2] else m0.copy()

    means = (0.0, float(v_lat), -float(v_lat))
    weights = np.zeros(3, dtype=float)
    for k in range(3):
        if valid[k]:
            like = math.exp(-0.5 * ((vd - means[k]) / sigma_vd) ** 2)
            weights[k] = float(prior[k]) * like
    total = float(weights.sum())
    if total > 0.0:
        prob = weights / total
    else:
        prob = np.array([1.0, 0.0, 0.0], dtype=float)
    return modes, prob
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    modes = np.asarray(modes, dtype=float)
    prob = np.asarray(prob, dtype=float)
    gt = np.asarray(gt, dtype=float)
    fdes = np.linalg.norm(modes[:, -1, :] - gt[-1, :], axis=1)
    best = int(np.argmin(fdes))
    min_fde = float(fdes[best])
    brier = float(min_fde + (1.0 - float(prob[best])) ** 2)
    return {"min_fde": min_fde, "best": best, "brier_min_fde": brier}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    candidates = []

    t_all = np.asarray(meas.get("t", []), dtype=float)
    s_all = np.asarray(meas.get("sensor", []), dtype=int)
    t_end = float(np.max(t_all)) if len(t_all) else 0.0

    # 1. Dropout detection: gap > 1.0 s between consecutive timestamps or after last timestamp
    for code in (0, 1, 2):
        ts = np.sort(t_all[s_all == code])
        if len(ts) < 2:
            continue
        diffs = np.diff(ts)
        max_gap = float(np.max(diffs))
        gap_idx = int(np.argmax(diffs))
        onset = float(ts[gap_idx])
        end_gap = t_end - float(ts[-1])
        if end_gap > max_gap:
            max_gap = end_gap
            onset = float(ts[-1])
        if max_gap > 1.0:
            candidates.append(
                {
                    "sensor": names[code],
                    "type": "dropout",
                    "onset": onset,
                    "score": float(max_gap / 1.0),
                    "code": code,
                    "estimate": None,
                }
            )

    # 2. Bias & Latency GLR from leave-one-out innovations
    min_tail = 10
    for code, row in (rows or {}).items():
        code = int(code)
        t = np.asarray(row.get("t", []), dtype=float)
        nu = np.asarray(row.get("nu", []), dtype=float)
        sd = np.asarray(row.get("sd", []), dtype=float)
        g = np.asarray(row.get("g", []), dtype=float)
        z_hat = np.asarray(row.get("z_hat", []), dtype=float)
        n = len(t)
        if n < min_tail or nu.ndim != 2:
            continue
        m = nu.shape[1]
        sd_safe = np.maximum(sd, 1e-9)
        nn = nu / sd_safe
        gn = g / sd_safe

        n_tail = np.arange(n, 0, -1, dtype=float)
        valid_tail = n_tail >= min_tail

        # Bias GLR: |sum nn|^2 / n_tail
        s_nn = np.cumsum(nn[::-1], axis=0)[::-1]
        glr_bias = np.sum(s_nn ** 2, axis=1) / n_tail
        glr_bias = np.where(valid_tail, glr_bias, 0.0)
        thr_bias = 25.0 + 4.0 * m
        i_b = int(np.argmax(glr_bias))
        score_b = float(glr_bias[i_b] / thr_bias)
        if score_b > 1.0:
            nu_tail = nu[i_b:]
            zh_tail = z_hat[i_b:]
            bias_vec = np.zeros(3, dtype=float)
            scale = 1.0
            if code != 0 and len(nu_tail) >= min_tail:
                nr = nu_tail[:, 0]
                zr = zh_tail[:, 0]
                b0 = float(np.mean(nr))
                sse_add = float(np.sum((nr - b0) ** 2))
                denom_zr = float(np.dot(zr, zr))
                if denom_zr > 1e-6:
                    k_scale = float(np.dot(zr, nr) / denom_zr)
                    sse_mul = float(np.sum((nr - k_scale * zr) ** 2))
                    if sse_mul < 0.85 * sse_add and abs(k_scale) > 0.03:
                        scale = 1.0 + k_scale
                        bias_vec[0] = 0.0
                    else:
                        bias_vec[0] = b0
                else:
                    bias_vec[0] = b0
                for j in range(1, m):
                    bias_vec[j] = float(np.mean(nu_tail[:, j]))
            else:
                bias_vec[:m] = np.mean(nu_tail, axis=0)
            candidates.append(
                {
                    "sensor": names[code],
                    "type": "bias",
                    "onset": float(t[i_b]),
                    "score": score_b,
                    "code": code,
                    "estimate": {"bias": bias_vec, "scale": float(scale)},
                }
            )

        # Latency GLR: (sum gn·nn)^2 / sum |gn|^2 for tau in (0.1, 1.0)
        gn_nn = np.sum(gn * nn, axis=1)
        gn_sq = np.sum(gn * gn, axis=1)
        s_gn_nn = np.cumsum(gn_nn[::-1])[::-1]
        s_gn_sq = np.cumsum(gn_sq[::-1])[::-1]
        tau_arr = s_gn_nn / np.maximum(s_gn_sq, 1e-12)
        valid_lat = valid_tail & (s_gn_sq > 1e-6) & (tau_arr > 0.1) & (tau_arr < 1.0)
        glr_lat = np.where(valid_lat, (s_gn_nn ** 2) / np.maximum(s_gn_sq, 1e-12), 0.0)
        thr_lat = 25.0
        i_l = int(np.argmax(glr_lat))
        score_l = float(glr_lat[i_l] / thr_lat)
        if score_l > 1.0:
            candidates.append(
                {
                    "sensor": names[code],
                    "type": "latency",
                    "onset": float(t[i_l]),
                    "score": score_l,
                    "code": code,
                    "estimate": float(tau_arr[i_l]),
                }
            )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    if not candidates:
        return {
            "sensor": None,
            "type": None,
            "onset": None,
            "score": 0.0,
            "code": None,
            "estimate": None,
            "candidates": [],
        }
    best = dict(candidates[0])
    best["candidates"] = candidates
    return best
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa = np.asarray(xa, dtype=float)
    Pa = np.asarray(Pa, dtype=float)
    xb = np.asarray(xb, dtype=float)
    Pb = np.asarray(Pb, dtype=float)
    Pa_inv = np.linalg.inv(Pa)
    Pb_inv = np.linalg.inv(Pb)
    Pa_inv_xa = Pa_inv @ xa
    Pb_inv_xb = Pb_inv @ xb
    best_tr = float("inf")
    best_w = 0.5
    best_P = None
    for w in np.linspace(0.0, 1.0, int(n_grid)):
        P_inv = w * Pa_inv + (1.0 - w) * Pb_inv
        P = np.linalg.inv(P_inv)
        tr = float(np.trace(P))
        if tr < best_tr:
            best_tr = tr
            best_w = float(w)
            best_P = P
    best_P = 0.5 * (best_P + best_P.T)
    x = best_P @ (best_w * Pa_inv_xa + (1.0 - best_w) * Pb_inv_xb)
    return x, best_P, best_w
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    t_scan, s_scan, z_scan, ego_scan = scan
    if not history or t_scan >= history[-1][0]:
        raise ValueError("Phép đo không đến muộn hơn thời điểm hiện tại trong lịch sử")
    idx = 0
    while idx < len(history) and history[idx][0] <= t_scan:
        idx += 1
    trk = copy.deepcopy(history[idx][4])
    new_history = list(history[:idx])
    replay = [(t_scan, s_scan, z_scan, ego_scan)] + [
        (h[0], h[1], h[2], h[3]) for h in history[idx:]
    ]
    for t, sensor, z, ego in replay:
        new_history.append((t, sensor, z, ego, copy.deepcopy(trk)))
        trk.predict(t)
        trk.update(sensor, t, z, ego)
    return trk, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    arr = np.asarray(s, dtype=float)
    g = np.zeros(len(arr), dtype=float)
    alarm = None
    for k, val in enumerate(arr):
        prev = g[k - 1] if k > 0 else 0.0
        if np.isfinite(val):
            g[k] = max(0.0, prev + float(val) - float(nu))
        else:
            g[k] = prev
        if alarm is None and g[k] > h:
            alarm = k
    return g, alarm
    # END BONUS
