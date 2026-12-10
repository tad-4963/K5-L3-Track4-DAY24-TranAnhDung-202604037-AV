"""Lời giải hợp nhất cảm biến và dự đoán trong mô phỏng 2D.

Đơn vị: mét, giây, radian. Mỗi thân hàm trong khối TODO được thay bằng
``NotImplementedError`` khi tạo bản học viên; các hàm vẫn nhập được độc lập.
"""
from __future__ import annotations

import numpy as np

from .world import hungarian_numpy, odom_cov, wrap

__all__ = [
    "ekf_predict", "beacon_update", "nis_statistic", "nees_statistic", "fuse_gyro",
    "interpolate_pose", "estimate_time_offset", "gate_and_associate", "predict_cv",
    "estimate_turn_rate", "predict_ctrv", "predict_static", "prediction_metrics",
    "innovation_whiteness", "cusum", "diagnose", "ci_heading", "retrodict", "cusum_delay",
]


def ekf_predict(x, P, ds, dtheta, cov=None):
    """Dự đoán pose Euler: tịnh tiến theo hướng đầu bước, sau đó quay.

    ``cov`` là hiệp phương sai 2×2 của (Δs, Δθ); mặc định dùng mô hình
    phương sai tăng theo quãng đường và góc quay trong ``world.odom_cov``.
    Trả pose và hiệp phương sai mới, không thay đổi đầu vào.
    """
    # BEGIN TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    ds = float(ds)
    dtheta = float(dtheta)
    c, s = float(np.cos(x[2])), float(np.sin(x[2]))
    x_new = np.array([x[0] + ds * c, x[1] + ds * s, float(wrap(x[2] + dtheta))], dtype=float)
    F = np.array([[1.0, 0.0, -ds * s], [0.0, 1.0, ds * c], [0.0, 0.0, 1.0]], dtype=float)
    G = np.array([[c, 0.0], [s, 0.0], [0.0, 1.0]], dtype=float)
    Q_u = odom_cov(ds, dtheta) if cov is None else np.asarray(cov, dtype=float)
    P_new = F @ P @ F.T + G @ Q_u @ G.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new
    # END TODO 1


def beacon_update(x, P, z, beacon, R):
    """Cập nhật range–bearing tới beacon, wrap innovation và dùng dạng Joseph.

    Trả ``(x_mới, P_mới, innovation, S)``; không thực hiện gating để NIS
    còn phản ánh cả các innovation lớn. Beacon trùng pose không có bearing.
    """
    # BEGIN TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    beacon = np.asarray(beacon, dtype=float)
    R = np.asarray(R, dtype=float)
    dx = float(beacon[0] - x[0])
    dy = float(beacon[1] - x[1])
    q = dx * dx + dy * dy
    r = float(np.sqrt(q))
    if r < 1e-9:
        raise ValueError("Beacon trùng pose không có bearing")
    z_hat = np.array([r, float(wrap(np.arctan2(dy, dx) - x[2]))], dtype=float)
    nu = np.array([z[0] - z_hat[0], float(wrap(z[1] - z_hat[1]))], dtype=float)
    H = np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]], dtype=float)
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    x_new = x + K @ nu
    x_new[2] = float(wrap(x_new[2]))
    A = np.eye(3, dtype=float) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new, nu, S
    # END TODO 2


def nis_statistic(nu, S):
    """Tính νᵀS⁻¹ν; bearing của innovation đã được wrap ở bước cập nhật."""
    # BEGIN TODO 2
    nu = np.asarray(nu, dtype=float)
    S = np.asarray(S, dtype=float)
    return float(nu @ np.linalg.solve(S, nu))
    # END TODO 2


def nees_statistic(error, P):
    """Tính NEES pose ba chiều sau khi đưa sai số hướng về [−π, π)."""
    # BEGIN TODO 2
    err = np.asarray(error, dtype=float).copy()
    err[2] = float(wrap(err[2]))
    P = np.asarray(P, dtype=float)
    return float(err @ np.linalg.solve(P, err))
    # END TODO 2


def fuse_gyro(odom, gyro, use_gyro=True):
    """Giữ Δs bánh xe, tích phân gyro nội suy trên mỗi khoảng [t−dt, t].

    Tích phân hình thang dùng các mẫu ở trong khoảng và hai đầu nội suy.
    Phương sai được truyền qua trọng số của chính các mẫu gyro độc lập,
    kể cả khi hai đầu dùng chung một mẫu. ``use_gyro=False`` sao chép odometry.
    """
    # BEGIN TODO 3
    if not use_gyro:
        return [
            {
                "t": float(o["t"]),
                "dt": float(o["dt"]),
                "ds": float(o["ds"]),
                "dtheta": float(o["dtheta"]),
                "cov": np.asarray(o["cov"], dtype=float).copy(),
            }
            for o in odom
        ]
    gt = np.asarray(gyro["t"], dtype=float)
    gr = np.asarray(gyro["rate"], dtype=float)
    gvar = float(gyro["variance"])
    n_g = len(gt)

    def _interp_weights(t_val: float):
        if t_val <= gt[0]:
            return [(0, 1.0)]
        if t_val >= gt[-1]:
            return [(n_g - 1, 1.0)]
        j = int(np.searchsorted(gt, t_val, side="right")) - 1
        j = min(max(j, 0), n_g - 2)
        alpha = (t_val - gt[j]) / (gt[j + 1] - gt[j])
        return [(j, 1.0 - alpha), (j + 1, alpha)]

    out = []
    for o in odom:
        t1 = float(o["t"])
        dt = float(o["dt"])
        t0 = t1 - dt
        inner = np.where((gt > t0) & (gt < t1))[0]
        pts = [t0] + [float(gt[i]) for i in inner] + [t1]
        node_w = [_interp_weights(t0)] + [[(int(i), 1.0)] for i in inner] + [_interp_weights(t1)]
        sample_w: dict[int, float] = {}
        for k in range(len(pts) - 1):
            h = pts[k + 1] - pts[k]
            if h <= 0.0:
                continue
            half = 0.5 * h
            for idx, w in node_w[k]:
                sample_w[idx] = sample_w.get(idx, 0.0) + half * w
            for idx, w in node_w[k + 1]:
                sample_w[idx] = sample_w.get(idx, 0.0) + half * w
        dtheta = sum(w * float(gr[idx]) for idx, w in sample_w.items())
        var_theta = gvar * sum(w * w for w in sample_w.values())
        cov = np.asarray(o["cov"], dtype=float).copy()
        cov[1, 1] = var_theta
        cov[0, 1] = 0.0
        cov[1, 0] = 0.0
        out.append(
            {
                "t": t1,
                "dt": dt,
                "ds": float(o["ds"]),
                "dtheta": float(dtheta),
                "cov": cov,
            }
        )
    return out
    # END TODO 3


def interpolate_pose(times, poses, t, nearest=False):
    """Nội suy vị trí tuyến tính, hướng theo cung ngắn; kẹp ngoài miền.

    ``nearest=True`` chọn mẫu gần nhất; khi bằng nhau chọn mẫu trước.
    """
    # BEGIN TODO 4
    times = np.asarray(times, dtype=float)
    poses = np.asarray(poses, dtype=float)
    t = float(t)
    if t <= times[0]:
        return poses[0].copy()
    if t >= times[-1]:
        return poses[-1].copy()
    idx = int(np.searchsorted(times, t, side="right")) - 1
    idx = min(max(idx, 0), len(times) - 2)
    t0, t1 = float(times[idx]), float(times[idx + 1])
    if nearest:
        return poses[idx].copy() if (t - t0) <= (t1 - t) else poses[idx + 1].copy()
    alpha = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
    p0, p1 = poses[idx], poses[idx + 1]
    xy = p0[:2] + alpha * (p1[:2] - p0[:2])
    th = float(wrap(p0[2] + alpha * float(wrap(p1[2] - p0[2]))))
    return np.array([xy[0], xy[1], th], dtype=float)
    # END TODO 4


def estimate_time_offset(data, taus=None):
    """Quét τ từ 0 đến 200 ms, trừ τ khỏi timestamp LiDAR và chấm NIS.

    Chỉ dùng odometry, beacon đã biết và số đo trước giây 18 của lượt 60 s,
    trước cửa sổ lỗi giữa lượt chạy và gồm lượt rẽ đầu để nhận dạng offset.
    Mỗi ứng viên chạy lại EKF tại thời điểm scan,
    chọn NIS trung bình nhỏ nhất (không gating). NIS/dof gần 1 dùng để
    kiểm nhất quán; chọn theo khoảng cách tới 1 có thể chọn sai offset khi
    nhiễu hữu hạn làm mọi ứng viên có NIS/dof dưới 1. Khác cách chọn
    «bản đồ sắc nét nhất» của ``time_offset.py`` đếm ô bị chiếm, cách này
    cần beacon và mô hình hiệp phương sai nhưng không cần dựng bản đồ.
    Không đọc ground truth, nhãn lỗi hoặc offset ẩn.
    """
    # BEGIN TODO 4
    taus = np.linspace(0.0, 0.2, 21) if taus is None else np.asarray(taus, dtype=float)
    t_limit = 18.0
    odom_all = fuse_gyro(data["odom"], data["gyro"], use_gyro=True)
    odom = [o for o in odom_all if o["t"] <= t_limit + 1e-9]
    if not odom:
        odom = odom_all
    t_max = odom[-1]["t"]
    raw_scans = [s for s in data["scans"] if s["t"] <= t_limit + 1e-9]
    beacons = np.asarray(data["beacons"], dtype=float)

    best_tau = float(taus[0])
    best_nis = float("inf")
    for tau in taus:
        tau = float(tau)
        scans = []
        for idx, scan in enumerate(raw_scans):
            st = float(scan["t"]) - tau
            if 0.0 <= st <= t_max:
                scans.append((st, idx, scan))
        scans.sort(key=lambda s: (s[0], s[1]))
        x = np.asarray(data["initial_pose"], dtype=float).copy()
        P = np.asarray(data["initial_cov"], dtype=float).copy()
        nises = []
        j = 0
        for o in odom:
            cursor = o["t"] - o["dt"]
            while j < len(scans) and scans[j][0] <= o["t"] + 1e-10:
                st, _si, scan = scans[j]
                if st + 1e-9 < cursor:
                    j += 1
                    continue
                frac = max(0.0, (st - cursor) / o["dt"])
                if frac > 0.0:
                    x, P = ekf_predict(x, P, o["ds"] * frac, o["dtheta"] * frac, o["cov"] * frac)
                cursor = st
                for bid, z in zip(scan["beacon_ids"], scan["z"]):
                    x, P, nu, S = beacon_update(x, P, z, beacons[int(bid)], scan["R"])
                    nises.append(nis_statistic(nu, S))
                j += 1
            frac = max(0.0, (o["t"] - cursor) / o["dt"])
            if frac > 0.0:
                x, P = ekf_predict(x, P, o["ds"] * frac, o["dtheta"] * frac, o["cov"] * frac)
        mean_nis = float(np.mean(nises)) if nises else float("inf")
        if mean_nis < best_nis:
            best_nis = mean_nis
            best_tau = tau
    return best_tau
    # END TODO 4


def gate_and_associate(cost, gate=9.21):
    """Ghép track–detection bằng chi bình phương rồi Hungarian.

    ``cost`` là NIS; chỉ giá trị hữu hạn, không âm và ≤ ``gate`` được ghép.
    Dummy riêng cho mỗi hàng giúp tối đa số cặp hợp lệ trước khi giảm chi phí.
    Trả danh sách cặp chỉ số và hai danh sách chưa ghép, kể cả ma trận rỗng.
    """
    # BEGIN TODO 5
    cost = np.asarray(cost, dtype=float)
    nr, nc = cost.shape
    if nr == 0 or nc == 0:
        return [], list(range(nr)), list(range(nc))
    valid = np.isfinite(cost) & (cost >= 0.0) & (cost <= gate)
    if not np.any(valid):
        return [], list(range(nr)), list(range(nc))
    dummy_cost = max(float(gate), 1.0) + 1.0
    big = (dummy_cost + 1.0) * 1e4
    aug = np.full((nr, nc + nr), big, dtype=float)
    aug[:, :nc] = np.where(valid, cost, big)
    for i in range(nr):
        aug[i, nc + i] = dummy_cost
    r_ind, c_ind = hungarian_numpy(aug)
    pairs = []
    matched_r = set()
    matched_c = set()
    for r, c in zip(r_ind, c_ind):
        r, c = int(r), int(c)
        if c < nc and valid[r, c]:
            pairs.append((r, c))
            matched_r.add(r)
            matched_c.add(c)
    unmatched_r = [i for i in range(nr) if i not in matched_r]
    unmatched_c = [j for j in range(nc) if j not in matched_c]
    return pairs, unmatched_r, unmatched_c
    # END TODO 5


def predict_cv(x4, times):
    """Dự đoán vị trí với trạng thái [x, y, vx, vy] và horizon tính bằng giây."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)
    return x4[:2] + t[:, None] * x4[2:]
    # END TODO 6


def estimate_turn_rate(history):
    """Ước lượng ω bằng hồi quy góc vận tốc đã unwrap của lịch sử track.

    Bỏ các mẫu đứng yên vì hướng của vận tốc gần không không xác định.
    """
    # BEGIN TODO 6
    valid = []
    for t, x in history:
        vx, vy = float(x[2]), float(x[3])
        if np.hypot(vx, vy) >= 0.1:
            valid.append((float(t), float(np.arctan2(vy, vx))))
    if len(valid) < 2:
        return 0.0
    ts = np.array([v[0] for v in valid], dtype=float)
    angles = np.unwrap([v[1] for v in valid])
    tc = ts - float(np.mean(ts))
    denom = float(np.dot(tc, tc))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(tc, angles - float(np.mean(angles))) / denom)
    # END TODO 6


def predict_ctrv(x4, times, omega=0.0):
    """Dự đoán quay đều; giới hạn ω→0 liên tục với mô hình CV."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)
    omega = float(omega)
    if abs(omega) < 1e-6:
        return predict_cv(x4, t)
    a = omega * t
    px = x4[0] + (x4[2] * np.sin(a) + x4[3] * (np.cos(a) - 1.0)) / omega
    py = x4[1] + (x4[2] * (1.0 - np.cos(a)) + x4[3] * np.sin(a)) / omega
    return np.column_stack((px, py))
    # END TODO 6


def predict_static(x4, times):
    """Baseline giữ nguyên vị trí hiện tại ở mọi horizon."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    t = np.asarray(times, dtype=float)
    return np.tile(x4[:2], (len(t), 1))
    # END TODO 6


def prediction_metrics(pred, gt, miss_threshold=0.5):
    """Trả ADE, FDE và miss theo sai số cuối quỹ đạo vượt ngưỡng mét.

    Chấp nhận một quỹ đạo N×2 hoặc một lô B×N×2; kết quả lấy trung bình lô.
    """
    # BEGIN TODO 6
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.ndim == 2:
        pred = pred[None, ...]
        gt = gt[None, ...]
    dists = np.linalg.norm(pred - gt, axis=-1)
    fdes = dists[:, -1]
    return {
        "ade": float(np.mean(dists)),
        "fde": float(np.mean(fdes)),
        "miss": float(np.mean(fdes > float(miss_threshold))),
    }
    # END TODO 6


def innovation_whiteness(nu, max_lag=20):
    """Tự tương quan chuẩn hoá sau trừ trung bình, không gồm lag 0.

    Với vector innovation, mỗi kênh được chuẩn hoá riêng rồi lấy trung bình
    tương quan. Dải tham chiếu ±1,96/√N; FAIL khi ít nhất 4/20 lag vượt dải.
    Chuỗi hằng có tương quan bằng 0. Đây là kiểm tra mô phỏng, không là chứng
    minh độc lập thống kê cho dữ liệu đã qua gating.
    """
    # BEGIN TODO 7
    arr = np.asarray(nu, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    ac_channels = np.zeros((d, max_lag), dtype=float)
    if n > 1:
        for c in range(d):
            e = arr[:, c] - float(np.mean(arr[:, c]))
            denom = float(np.dot(e, e))
            if denom > 1e-15:
                for k in range(1, max_lag + 1):
                    if k < n:
                        ac_channels[c, k - 1] = float(np.dot(e[:-k], e[k:]) / denom)
    ac = np.mean(ac_channels, axis=0) if d > 0 else np.zeros(max_lag, dtype=float)
    bound = float(1.96 / np.sqrt(n)) if n > 0 else float("inf")
    outside = int(np.sum(np.abs(ac) > bound))
    fail = bool(outside >= int(np.ceil(0.2 * max_lag)))
    return {
        "autocorrelation": ac,
        "bound": bound,
        "outside": outside,
        "fraction_outside": float(outside / max_lag),
        "fail": fail,
    }
    # END TODO 7


def cusum(scores, nu=0.5, h=4.5):
    """CUSUM một phía g←max(0,g+s−ν); báo động tại mọi mẫu g>h."""
    # BEGIN TODO 7
    s = np.asarray(scores, dtype=float)
    g = np.zeros(len(s), dtype=float)
    for k in range(len(s)):
        prev = g[k - 1] if k > 0 else 0.0
        g[k] = max(0.0, prev + float(s[k]) - float(nu))
    alarms = g > float(h)
    return {"g": g, "alarms": alarms}
    # END TODO 7


def diagnose(diag, method="cusum", h=4.5, window=20, return_trace=False):
    """Phân loại lỗi từ residual quan sát, không đọc nhãn hoặc ground truth.

    Ước lượng mức nền bằng median/MAD trong 10 giây đầu (tối đa 1/3 lượt).
    NIS cửa sổ dùng NIS beacon hai bậc tự do để báo động, rồi dùng residual
    chuẩn hoá để định vị cảm biến. CUSUM tích luỹ từng kênh residual.
    Onset là thời điểm báo động, không phải thời điểm lỗi thật.
    ``return_trace=True`` thêm các lần chuyển từ không báo sang báo của
    từng kênh, phục vụ đếm sự kiện báo giả thay vì chỉ đếm báo đầu tiên.
    """
    # BEGIN TODO 7
    channels = (
        ("wheel_residual", "wheel_slip"),
        ("gyro_residual", "gyro_drift"),
        ("time_residual", "lidar_jump"),
    )
    t = np.asarray(diag["t"], dtype=float)
    nis = np.asarray(diag["nis"], dtype=float)
    n = len(t)
    if n == 0:
        res = {"fault": "none", "onset": None}
        if return_trace:
            res["events"] = []
        return res

    base_count = int(np.sum((t - t[0]) <= 10.0))
    n_base = min(max(base_count, 1), max(1, n // 3))

    z_map = {}
    for key, _fault in channels:
        v = np.asarray(diag[key], dtype=float)
        base = v[:n_base]
        med = float(np.median(base))
        mad = float(np.median(np.abs(base - med)))
        floor = 5e-4 if key == "gyro_residual" else 1e-3
        scale = max(1.4826 * mad, floor)
        z_map[key] = np.abs(v - med) / scale

    events = []
    if method == "cusum":
        for key, fault_name in channels:
            out = cusum(z_map[key], nu=2.5, h=float(h))
            alarms = out["alarms"]
            for k in range(n):
                if alarms[k] and (k == 0 or not alarms[k - 1]):
                    events.append({"fault": fault_name, "onset": float(t[k])})
    else:
        w = max(1, int(window))
        csum = np.cumsum(np.r_[0.0, nis])
        idx_arr = np.arange(n)
        starts = np.maximum(0, idx_arr - w + 1)
        counts = idx_arr - starts + 1
        nis_win = (csum[idx_arr + 1] - csum[starts]) / counts
        alarms = nis_win > float(h)
        for k in range(n):
            if alarms[k] and (k == 0 or not alarms[k - 1]):
                s0 = int(starts[k])
                best_fault = max(
                    channels,
                    key=lambda ch: float(np.max(z_map[ch[0]][s0 : k + 1])),
                )[1]
                events.append({"fault": best_fault, "onset": float(t[k])})

    events.sort(key=lambda e: e["onset"])
    if events:
        res = {"fault": events[0]["fault"], "onset": events[0]["onset"]}
    else:
        res = {"fault": "none", "onset": None}
    if return_trace:
        res["events"] = events
    return res
    # END TODO 7


def ci_heading(theta_a, var_a, theta_b, var_b):
    """Covariance intersection hai heading có tương quan chưa biết.

    Tối thiểu phương sai CI vô hướng chọn nguồn chính xác hơn; khi phương
    sai bằng nhau chọn trọng số 1/2. Nội suy góc theo cung ngắn qua ±π.
    """
    # BEGIN BONUS
    var_a = float(var_a)
    var_b = float(var_b)
    if abs(var_a - var_b) <= 1e-12:
        w = 0.5
    elif var_a < var_b:
        w = 1.0
    else:
        w = 0.0
    var = 1.0 / (w / var_a + (1.0 - w) / var_b)
    diff = float(wrap(float(theta_b) - float(theta_a)))
    theta = float(wrap(float(theta_a) + (1.0 - w) * diff))
    return theta, float(var)
    # END BONUS


def retrodict(x, P, z, H, R, F, Q):
    """Cập nhật số đo trễ của mô hình tuyến tính x_hiện=F x_cũ+w.

    Khôi phục moment cũ từ F,Q; dùng hiệp phương sai chéo F P_cũ Hᵀ
    để cập nhật trực tiếp trạng thái hiện tại. Cần F khả nghịch và P−Q PSD.
    """
    # BEGIN BONUS
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    H = np.asarray(H, dtype=float)
    R = np.asarray(R, dtype=float)
    F = np.asarray(F, dtype=float)
    Q = np.asarray(Q, dtype=float)
    x_old = np.linalg.solve(F, x)
    F_inv = np.linalg.inv(F)
    P_old = F_inv @ (P - Q) @ F_inv.T
    P_old = 0.5 * (P_old + P_old.T)
    C = F @ P_old @ H.T
    S = H @ P_old @ H.T + R
    K = np.linalg.solve(S, C.T).T
    x_new = x + K @ (z - H @ x_old)
    P_new = P - K @ S @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new
    # END BONUS


def cusum_delay(slopes, seed=0):
    """Đo độ trễ CUSUM trên mô phỏng residual chuẩn hoá trôi tuyến tính.

    Lỗi bắt đầu ở 10 s, lấy mẫu 10 Hz trong 120 s; dùng chung nhiễu cho
    các dốc để so sánh công bằng. Không phát hiện trả độ trễ vô cực.
    """
    # BEGIN BONUS
    slopes = np.asarray(slopes, dtype=float)
    rng = np.random.default_rng(int(seed))
    t = np.arange(0.0, 120.0, 0.1)
    noise = rng.normal(0.0, 1.0, len(t))
    delays = []
    for slope in slopes:
        signal = np.abs(noise + float(slope) * np.maximum(0.0, t - 10.0))
        out = cusum(signal, nu=2.0, h=4.5)
        idx = np.where((t >= 10.0) & out["alarms"])[0]
        delays.append(float(t[idx[0]] - 10.0) if len(idx) else float("inf"))
    return {"slopes": slopes, "delay": np.array(delays, dtype=float)}
    # END BONUS
