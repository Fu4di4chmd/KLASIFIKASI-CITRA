import csv
import os
from pathlib import Path
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent


def _glcm_4dir(gray_q, levels=16, d=5):
    """Menghitung GLCM simetris rata-rata 4 arah (0, 45, 90, 135 derajat)."""
    pairs = [
        (gray_q[:, :-d], gray_q[:, d:]),
        (gray_q[d:, :-d], gray_q[:-d, d:]),
        (gray_q[:-d, :], gray_q[d:, :]),
        (gray_q[:-d, :-d], gray_q[d:, d:]),
    ]
    p_total = np.zeros((levels, levels), dtype=np.float64)
    for a, b in pairs:
        g = np.bincount((a * levels + b).ravel(), minlength=levels ** 2).reshape(levels, levels).astype(np.float64)
        g = g + g.T
        p_total += g / (np.sum(g) or 1.0)
    p = p_total / 4.0

    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
    mask = p > 0
    entropy = float(-np.sum(p[mask] * np.log2(p[mask])))
    contrast = float(np.sum(((ii - jj) ** 2) * p))
    mu_i = np.sum(ii * p)
    mu_j = np.sum(jj * p)
    sig_i = np.sqrt(np.sum(((ii - mu_i) ** 2) * p))
    sig_j = np.sqrt(np.sum(((jj - mu_j) ** 2) * p))
    correlation = float(np.sum((ii - mu_i) * (jj - mu_j) * p) / (sig_i * sig_j + 1e-9))
    energy = float(np.sum(p ** 2))
    homogeneity = float(np.sum(p / (1.0 + np.abs(ii - jj))))
    return [contrast, energy, correlation, entropy, homogeneity]


def ekstrak_fitur_klasik(image_path):
    """
    Mengekstrak 24 Fitur Citra:
    - 6 Fitur RGB (Mean R/G/B, Std R/G/B) dari citra RGB penuh
    - 5 Fitur GLCM (Contrast, Energy, Correlation, Entropy, Homogeneity)
      pada citra resize 256x256, 16 gray level, simetris 4 arah, d=5
    - 5 Fitur Warna & Spasial (256x256):
      Mean_Saturation, Colorfulness, Orientation_Entropy, Center_Edge_Ratio, Spatial_Grid_Std
    - 8 Fitur HOG Orientasi Tepi Sobel (HOG_Bin_1 .. HOG_Bin_8) pada 256x256
    """
    with Image.open(image_path) as source:
        if source.width < 2 or source.width * source.height > 20_000_000:
            raise ValueError('Dimensi gambar tidak didukung.')
        rgb_full = source.convert('RGB')
        arr = np.array(rgb_full, dtype=np.float64)
        arr_256 = np.array(rgb_full.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float64)

    # 1. 6 Fitur RGB pada citra penuh
    mean_r = float(np.mean(arr[:, :, 0]))
    mean_g = float(np.mean(arr[:, :, 1]))
    mean_b = float(np.mean(arr[:, :, 2]))
    std_r = float(np.std(arr[:, :, 0]))
    std_g = float(np.std(arr[:, :, 1]))
    std_b = float(np.std(arr[:, :, 2]))

    skew_r = float(np.mean(((arr[:, :, 0] - mean_r) / (std_r or 1.0)) ** 3))
    skew_g = float(np.mean(((arr[:, :, 1] - mean_g) / (std_g or 1.0)) ** 3))
    skew_b = float(np.mean(((arr[:, :, 2] - mean_b) / (std_b or 1.0)) ** 3))

    # 2. Fitur pada resolusi seragam 256x256
    r, g, b = arr_256[:, :, 0], arr_256[:, :, 1], arr_256[:, :, 2]
    mx = np.max(arr_256, axis=2)
    mn = np.min(arr_256, axis=2)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0.0)
    mean_saturation = float(np.mean(sat))

    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2)
        + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )

    gray = 0.299 * r + 0.587 * g + 0.114 * b

    # 5 Fitur GLCM 4 arah (d=5, 16 gray levels)
    levels = 16
    q = np.clip((gray / 256.0 * levels).astype(int), 0, levels - 1)
    fitur_5_glcm = _glcm_4dir(q, levels=levels, d=5)

    # Gradien Sobel 3x3 -> Orientation_Entropy, Center_Edge_Ratio, HOG 8-bin
    gx = (gray[1:-1, 2:] - gray[1:-1, :-2]) * 2.0 + (gray[:-2, 2:] - gray[:-2, :-2]) + (gray[2:, 2:] - gray[2:, :-2])
    gy = (gray[2:, 1:-1] - gray[:-2, 1:-1]) * 2.0 + (gray[2:, :-2] - gray[:-2, :-2]) + (gray[2:, 2:] - gray[:-2, 2:])
    mag = np.hypot(gx, gy)

    ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
    bins = np.clip((ang * 8).astype(int), 0, 7)
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=8)
    p = hist / (np.sum(hist) + 1e-9)
    orientation_entropy = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    fitur_8_hog = [float(v) for v in p.tolist()]

    center_edge_ratio = float(np.mean(mag[64:192, 64:192]) / (np.mean(mag) + 1e-9))

    g4 = gray.reshape(4, 64, 4, 64).mean(axis=(1, 3))
    spatial_grid_std = float(np.std(g4))

    fitur_6_rgb = [mean_r, mean_g, mean_b, std_r, std_g, std_b]
    fitur_5_spasial = [
        mean_saturation,
        colorfulness,
        orientation_entropy,
        center_edge_ratio,
        spatial_grid_std,
    ]
    fitur_24 = fitur_6_rgb + fitur_5_glcm + fitur_5_spasial + fitur_8_hog

    return {
        'fitur_6_rgb': fitur_6_rgb,
        'glcm': fitur_5_glcm,
        'fitur_5_spasial': fitur_5_spasial,
        'hog_8': fitur_8_hog,
        'fitur_24_lengkap': fitur_24,
        'fitur_11_lengkap': fitur_24,  # alias kompatibilitas
        'skew_rgb': [skew_r, skew_g, skew_b],
    }


def build_dataset_csv(base_dir='dataset', output_csv='dataset_24_fitur_sepatu.csv'):
    """
    Memindai seluruh citra di dalam 2 folder kelas:
    - dataset/Rapi
    - dataset/Berantakan
    Menyimpan 24 fitur (6 RGB + 5 GLCM + 5 Warna/Spasial + 8 HOG) ke dalam CSV.
    """
    base_path = Path(base_dir) if Path(base_dir).is_absolute() else BASE / base_dir
    out_path = Path(output_csv) if Path(output_csv).is_absolute() else BASE / output_csv
    class_dirs = [
        ('Rapi', 'Rapi'),
        ('Berantakan', 'Berantakan'),
    ]
    rows = []
    no = 1
    for folder_name, label in class_dirs:
        folder_path = base_path / folder_name
        if not folder_path.exists():
            continue
        for fname in sorted(os.listdir(folder_path)):
            fpath = folder_path / fname
            if fpath.is_file() and fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                res = ekstrak_fitur_klasik(fpath)
                f24 = res['fitur_24_lengkap']
                rows.append([
                    no,
                    f"{base_dir}/{folder_name}/{fname}",
                    fname,
                    *[f"{v:.4f}" for v in f24],
                    label,
                ])
                print(f"[{no:03d}] {label:10s} | {fname:30s} -> 24 Fitur berhasil diekstrak")
                no += 1

    header = [
        'No', 'Folder_Path', 'Nama_Sampel',
        'Mean_R', 'Mean_G', 'Mean_B',
        'Std_R', 'Std_G', 'Std_B',
        'GLCM_Contrast', 'GLCM_Energy', 'GLCM_Correlation', 'GLCM_Entropy', 'GLCM_Homogeneity',
        'Mean_Saturation', 'Colorfulness', 'Orientation_Entropy', 'Center_Edge_Ratio', 'Spatial_Grid_Std',
        'HOG_Bin_1', 'HOG_Bin_2', 'HOG_Bin_3', 'HOG_Bin_4', 'HOG_Bin_5', 'HOG_Bin_6', 'HOG_Bin_7', 'HOG_Bin_8',
        'Label_Kelas',
    ]

    if not rows or len({row[-1] for row in rows}) != 2:
        raise ValueError('Folder Rapi dan Berantakan harus berisi gambar.')
    tmp_csv = str(out_path) + '.tmp'
    with open(tmp_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp_csv, out_path)

    print(f"\nSelesai! Total {len(rows)} citra (24 fitur) diekstrak ke {out_path}")


if __name__ == '__main__':
    build_dataset_csv()
