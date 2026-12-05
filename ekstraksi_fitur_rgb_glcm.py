import csv
import os
import numpy as np
from PIL import Image

def ekstrak_fitur_klasik(image_path):
    """
    Mengekstrak 11 Fitur Citra sesuai PPT:
    - 3 Fitur Rata-rata (Mean R, Mean G, Mean B) -> Pers. (2)
    - 3 Fitur Standar Deviasi (Std R, Std G, Std B) -> Pers. (3)
    - 5 Fitur Tekstur GLCM (Contrast, Energy, Correlation, Entropy, Homogeneity) -> Pers. (5-9)
    """
    with Image.open(image_path) as source:
        if source.width < 2 or source.width * source.height > 20_000_000:
            raise ValueError('Dimensi gambar tidak didukung.')
        arr = np.array(source.convert('RGB'), dtype=np.float64)

    # 1. 3 Fitur Mean RGB -> Pers. (2)
    mean_r = float(np.mean(arr[:, :, 0]))
    mean_g = float(np.mean(arr[:, :, 1]))
    mean_b = float(np.mean(arr[:, :, 2]))

    # 2. 3 Fitur Standar Deviasi RGB -> Pers. (3)
    std_r = float(np.std(arr[:, :, 0]))
    std_g = float(np.std(arr[:, :, 1]))
    std_b = float(np.std(arr[:, :, 2]))

    # Opsional: Skewness RGB -> Pers. (4)
    skew_r = float(np.mean(((arr[:, :, 0] - mean_r) / (std_r or 1.0)) ** 3))
    skew_g = float(np.mean(((arr[:, :, 1] - mean_g) / (std_g or 1.0)) ** 3))
    skew_b = float(np.mean(((arr[:, :, 2] - mean_b) / (std_b or 1.0)) ** 3))

    # 3. 5 Fitur GLCM (16 gray levels, d=1, theta=0 derajat horizontal sesuai Slide 14)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    levels = 16
    q = np.clip((gray / 256.0 * levels).astype(int), 0, levels - 1)

    
    # Pasangan piksel referensi (x, y) dan tetangga kanan (x, y+1) -> d=1, theta=0°
    glcm = np.bincount((q[:, :-1] * levels + q[:, 1:]).ravel(), minlength=levels**2).reshape(levels, levels).astype(np.float64)
    
    # Normalisasi matriks menjadi P(i,j) -> Slide 17
    P = glcm / (np.sum(glcm) or 1.0)

    ii, jj = np.meshgrid(np.arange(levels), np.arange(levels), indexing='ij')
    
    # Pers. (5): Entropy
    mask = P > 0
    entropy = float(-np.sum(P[mask] * np.log2(P[mask])))
    
    # Pers. (6): Contrast
    contrast = float(np.sum(((ii - jj) ** 2) * P))
    
    # Pers. (7): Correlation
    mu_i = np.sum(ii * P)
    mu_j = np.sum(jj * P)
    sig_i = np.sqrt(np.sum(((ii - mu_i) ** 2) * P))
    sig_j = np.sqrt(np.sum(((jj - mu_j) ** 2) * P))
    correlation = float(np.sum((ii - mu_i) * (jj - mu_j) * P) / (sig_i * sig_j + 1e-9))
    
    # Pers. (8): Energy
    energy = float(np.sum(P ** 2))
    
    # Pers. (9): Homogeneity
    homogeneity = float(np.sum(P / (1.0 + np.abs(ii - jj))))

    fitur_6_rgb = [mean_r, mean_g, mean_b, std_r, std_g, std_b]
    # Urutan disamakan dengan Slide 12: Contrast, Energy, Correlation, Entropy, Homogeneity
    fitur_5_glcm = [contrast, energy, correlation, entropy, homogeneity]

    return {
        'fitur_6_rgb': fitur_6_rgb,
        'glcm': fitur_5_glcm,
        'fitur_11_lengkap': fitur_6_rgb + fitur_5_glcm,
        'skew_rgb': [skew_r, skew_g, skew_b]
    }

def build_dataset_csv(base_dir='dataset', output_csv='dataset_11_fitur_sepatu.csv'):
    """
    Memindai seluruh citra di dalam 2 folder kelas:
    - dataset/Rapi
    - dataset/Berantakan
    Menyimpan 11 fitur (6 RGB + 5 GLCM) ke dalam CSV.
    """
    class_dirs = [
        ('Rapi', 'Rapi'),
        ('Berantakan', 'Berantakan'),
    ]
    rows = []
    no = 1
    for folder_name, label in class_dirs:
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.exists(folder_path):
            continue
        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                fpath = os.path.join(folder_path, fname)
                res = ekstrak_fitur_klasik(fpath)
                f11 = res['fitur_11_lengkap']
                
                rows.append([
                    no,
                    f"{base_dir}/{folder_name}/{fname}",
                    fname,
                    # 6 Fitur RGB (Mean & Std)
                    f"{f11[0]:.4f}", f"{f11[1]:.4f}", f"{f11[2]:.4f}",
                    f"{f11[3]:.4f}", f"{f11[4]:.4f}", f"{f11[5]:.4f}",
                    # 5 Fitur GLCM
                    f"{f11[6]:.4f}", f"{f11[7]:.4f}", f"{f11[8]:.4f}",
                    f"{f11[9]:.4f}", f"{f11[10]:.4f}",
                    label
                ])
                print(f"[{no:03d}] {label:10s} | {fname:30s} -> 11 Fitur berhasil diekstrak")
                no += 1

    header = [
        'No', 'Folder_Path', 'Nama_Sampel',
        'Mean_R', 'Mean_G', 'Mean_B',
        'Std_R', 'Std_G', 'Std_B',
        'GLCM_Contrast', 'GLCM_Energy', 'GLCM_Correlation', 'GLCM_Entropy', 'GLCM_Homogeneity',
        'Label_Kelas'
    ]

    if not rows or len({row[-1] for row in rows}) != 2:
        raise ValueError('Folder Rapi dan Berantakan harus berisi gambar.')
    tmp_csv = str(output_csv) + '.tmp'
    with open(tmp_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp_csv, output_csv)

    print(f"\nSelesai! Total {len(rows)} citra (11 fitur) diekstrak ke {output_csv}")

if __name__ == '__main__':
    build_dataset_csv()