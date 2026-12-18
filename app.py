# SPK Identifikasi Ketidakwajaran Produktivitas Padi (K-Means)

import io
import os
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

FOLDER = os.path.dirname(os.path.abspath(__file__))
PATH_MODEL = os.path.join(FOLDER, "model_kmeans_padi.pkl") 
PATH_DATA = os.path.join(FOLDER, "Data_Padi.csv")

st.set_page_config(page_title="PadiTrack", page_icon="🌾", layout="wide")


# fungsi bantu
def ubah_angka(teks):
    #Ubah teks angka jadi float. Terima format Indonesia (1.329.536,50) maupun biasa
    t = str(teks).strip().replace(" ", "")
    if t == "":
        raise ValueError("belum diisi")
    if not re.fullmatch(r"[\d.,]+", t):
        raise ValueError("hanya boleh angka, titik, dan koma")

    if "." in t and "," in t:
        # tanda yang paling kanan dianggap desimal
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif "," in t:
        t = t.replace(",", ".")
    elif "." in t:
        # 323.589 -> ribuan, 1.5 -> desimal
        if re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
            t = t.replace(".", "")
    try:
        return float(t)
    except ValueError:
        raise ValueError("format angka tidak dikenali")


@st.cache_resource
def muat_model():
    m = joblib.load(PATH_MODEL)
    sentroid = np.asarray(m["centroids"], dtype=float).ravel()
    keterangan = {int(k): v for k, v in m["keterangan"].items()}
    return sentroid, keterangan


def klasifikasi(produktivitas, sentroid):
    # Tiap nilai dimasukkan ke sentroid terdekat. Hasil: nomor klaster (mulai 1)
    x = np.asarray(produktivitas, dtype=float).reshape(-1, 1)
    jarak = np.abs(x - sentroid.reshape(1, -1))
    return jarak.argmin(axis=1) + 1


def siapkan_data(df):
    kurang = {"Produksi", "Luas Panen"} - set(df.columns)
    if kurang:
        raise ValueError("Kolom tidak ditemukan: " + ", ".join(sorted(kurang)))
    df = df.copy()
    for kol in ("Produksi", "Luas Panen"):
        if not pd.api.types.is_numeric_dtype(df[kol]):
            df[kol] = df[kol].apply(lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else ubah_angka(v))
        df[kol] = pd.to_numeric(df[kol], errors="coerce")
    awal = len(df)
    df = df.dropna(subset=["Produksi", "Luas Panen"])
    df = df[df["Luas Panen"] > 0].reset_index(drop=True)
    df["Produktivitas"] = df["Produksi"] / df["Luas Panen"]
    return df, awal - len(df)


def beri_klaster(df, sentroid, keterangan):
    df = df.copy()
    df["Klaster"] = klasifikasi(df["Produktivitas"], sentroid)
    df["Keterangan"] = df["Klaster"].map(keterangan)
    return df


def baca_csv(file):
    teks = file.getvalue().decode("utf-8-sig", errors="ignore")
    baris_pertama = teks.splitlines()[0] if teks.strip() else ""
    sep = max([",", ";", "\t"], key=baris_pertama.count)
    df = pd.read_csv(io.StringIO(teks), sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


@st.cache_data
def muat_data():
    df, _ = siapkan_data(pd.read_csv(PATH_DATA))
    return df


# muat model & data
if not (os.path.exists(PATH_MODEL) and os.path.exists(PATH_DATA)):
    st.error("File model_kmeans_padi.pkl atau Data_Padi.csv tidak ditemukan di folder aplikasi.")
    st.stop()

sentroid, keterangan = muat_model()
K = len(sentroid)
data = beri_klaster(muat_data(), sentroid, keterangan)

# warna per klaster: wajar biru, tidak wajar oranye/merah
WARNA = {}
for n in range(1, K + 1):
    if keterangan[n] == "Wajar":
        WARNA[n] = "tab:blue"
    elif "rendah" in keterangan[n].lower():
        WARNA[n] = "tab:orange"
    else:
        WARNA[n] = "tab:red"

# Tampilan
st.title("🌾 Identifikasi Ketidakwajaran Produktivitas Padi")
st.write("Aplikasi ini untuk mengelompokkan produktivitas padi berdasarkan nilai produksi dan luas panen.")

tab1, tab2= st.tabs(["Cek Satu Data", "Cek Banyak Data (CSV)"])

# TAB 1
with tab1:
    st.subheader("Masukkan data panen")
    kiri, kanan = st.columns(2)

    with kiri:
        t_prod = st.text_input("Produksi (ton)" )
        t_luas = st.text_input("Luas panen (hektar)")

        # tampilkan angka yang terbaca supaya bisa dicek
        nilai = {}
        for nama, teks in (("Produksi", t_prod), ("Luas panen", t_luas)):
            try:
                nilai[nama] = ubah_angka(teks)
                st.caption(f"{nama} terbaca: {nilai[nama]:,.2f}".replace(",", "#").replace(".", ",").replace("#", "."))
            except ValueError as e:
                nilai[nama] = None
                st.caption(f":red[{nama}: {e}]")
        tombol = st.button("Periksa", type="primary")

    with kanan:
        if not tombol:
            st.info("Isi produksi dan luas panen, lalu klik Periksa.")
        else:
            produksi, luas = nilai["Produksi"], nilai["Luas panen"]
            if produksi is None or luas is None:
                st.error("Isian angka masih salah, perbaiki dulu.")
            elif luas <= 0:
                st.error("Luas panen harus lebih dari 0.")
            else:
                prod = produksi / luas
                klaster = int(klasifikasi([prod], sentroid)[0])
                ket = keterangan[klaster]

                st.metric("Produktivitas (ton/ha)", f"{prod:.3f}")
                if ket == "Wajar":
                    st.success(f"Klaster {klaster}: {ket}")
                else:
                    st.warning(f"Klaster {klaster}: {ket}")

                st.write("Jarak ke tiap sentroid:")
                st.dataframe(pd.DataFrame({
                    "Klaster": [f"C{n}" for n in range(1, K + 1)],
                    "Sentroid": sentroid,
                    "Jarak": np.abs(prod - sentroid),
                }).round(3), hide_index=True)

                fig, ax = plt.subplots(figsize=(7, 2.6))
                for n in range(1, K + 1):
                    sel = data["Klaster"] == n
                    ax.scatter(data.loc[sel, "Produktivitas"], np.zeros(sel.sum()),
                               c=WARNA[n], s=18, alpha=0.6, label=f"Klaster {n}")
                ax.scatter([prod], [0], c="black", marker="*", s=250, label="Data Anda", zorder=5)
                ax.set_yticks([])
                ax.set_xlabel("Produktivitas (ton/ha)")
                ax.legend(fontsize=7, ncol=4)
                st.pyplot(fig)
                plt.close(fig)

                st.caption("Hasil ini hanya indikasi. Data yang terindikasi tidak wajar sebaiknya dicek lagi ke sumber datanya.")

# TAB 2
with tab2:
    st.subheader("Cek banyak data sekaligus")
    st.write("File CSV harus punya kolom **Produksi** dan **Luas Panen**. Kolom lain "
             "(misalnya Provinsi dan Tahun) ikut dibawa ke hasil. Format angka Indonesia "
             "(1.329.536,00) dan pemisah titik koma bisa dibaca.")

    contoh = data[["Provinsi", "Tahun", "Produksi", "Luas Panen"]].head(5)
    st.download_button("Unduh contoh format CSV", contoh.to_csv(index=False).encode("utf-8"),
                       "contoh_input.csv", "text/csv")

    file = st.file_uploader("Pilih file CSV", type="csv")
    if file is not None:
        try:
            df_in, dibuang = siapkan_data(baca_csv(file))
            hasil = beri_klaster(df_in, sentroid, keterangan)
            st.success(f"{len(hasil)} baris berhasil diproses.")
            if dibuang:
                st.warning(f"{dibuang} baris dibuang karena produksi/luas panen kosong atau luas panen 0.")

            st.dataframe(hasil.round(3), hide_index=True)

            ringkas = hasil["Keterangan"].value_counts().rename_axis("Keterangan").reset_index(name="Jumlah")
            st.write("Ringkasan hasil:")
            st.dataframe(ringkas, hide_index=True)

            st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                               "hasil_klasterisasi.csv", "text/csv")
        except Exception as e:
            st.error(f"File tidak bisa diproses: {e}")

