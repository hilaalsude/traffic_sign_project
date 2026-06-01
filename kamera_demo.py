import cv2
import numpy as np
import tensorflow as tf
import time
import os
import threading
import tempfile
from gtts import gTTS
import pygame
from collections import deque

MODEL_DOSYASI = 'traffic_sign_model.keras'
SINIF_DOSYASI = 'class_names_tr.txt'
GORUNTU_BOYUTU = 64
GUVEN_ESIGI = 0.90          # Sadece %90 ve uzeri seslendirilir
SESLI_BEKLEME = 4.0
KARE_BOYUTU = 200
TAHMIN_ATLAMA = 3
STABIL_ESIK = 5             # Ayni isaret arka arkaya kac kez gelmeli

pygame.mixer.init()

def tr_duzenle(metin):
    return (metin
        .replace('\u0131','i').replace('\u0130','I')
        .replace('\u00f6','o').replace('\u00d6','O')
        .replace('\u00fc','u').replace('\u00dc','U')
        .replace('\u011f','g').replace('\u011e','G')
        .replace('\u015f','s').replace('\u015e','S')
        .replace('\u00e7','c').replace('\u00c7','C'))

ses_aktif = False
ses_kilidi = threading.Lock()

def seslendir(metin):
    global ses_aktif
    if ses_aktif:
        return
    def _seslendir():
        global ses_aktif
        with ses_kilidi:
            ses_aktif = True
            try:
                tts = gTTS(text=metin, lang='tr', slow=False)
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
                tmp.close()
                tts.save(tmp.name)
                pygame.mixer.music.load(tmp.name)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    time.sleep(0.05)
                pygame.mixer.music.unload()
                os.remove(tmp.name)
            except Exception as e:
                print(f"Ses hatasi: {e}")
            finally:
                ses_aktif = False
    threading.Thread(target=_seslendir, daemon=True).start()

if not os.path.exists(MODEL_DOSYASI):
    print("HATA: traffic_sign_model.keras bulunamadi!"); exit(1)
if not os.path.exists(SINIF_DOSYASI):
    print("HATA: class_names_tr.txt bulunamadi!"); exit(1)

print("Model yukleniyor...")
model = tf.keras.models.load_model(MODEL_DOSYASI)
model.predict(np.zeros((1, GORUNTU_BOYUTU, GORUNTU_BOYUTU, 3), dtype='float32'), verbose=0)
print("Model hazir.")

with open(SINIF_DOSYASI, 'r', encoding='utf-8') as f:
    sinif_isimleri = [s.strip() for s in f.readlines() if s.strip()]

def tahmin_et(bolge):
    yeni = cv2.resize(bolge, (GORUNTU_BOYUTU, GORUNTU_BOYUTU))
    norm = yeni.astype('float32') / 255.0
    sonuc = model.predict(np.expand_dims(norm, 0), verbose=0)[0]
    idx = int(np.argmax(sonuc))
    return idx, float(sonuc[idx])

kamera = cv2.VideoCapture(0)
if not kamera.isOpened():
    print("HATA: Kamera acilamadi!"); exit(1)
kamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
print("Hazir. Trafik isaretini kareye tutun. Cikis: Q\n")

son_sesli_isaret = None
son_sesli_zaman = 0
gosterilen_isaret = "Bekleniyor"
gosterilen_guven = 0.0
kare_sayaci = 0

# Son STABIL_ESIK tahmini tut - stabilite icin
son_tahminler = deque(maxlen=STABIL_ESIK)

while True:
    ret, kare = kamera.read()
    if not ret:
        time.sleep(0.05)
        continue

    h, w = kare.shape[:2]
    cx, cy = w // 2, h // 2
    yari = KARE_BOYUTU // 2
    bolge = kare[cy-yari:cy+yari, cx-yari:cx+yari]

    kare_sayaci += 1
    if kare_sayaci % TAHMIN_ATLAMA == 0 and bolge.size > 0:
        idx, guven = tahmin_et(bolge)

        if guven >= GUVEN_ESIGI and idx < len(sinif_isimleri):
            son_tahminler.append(idx)

            # Ayni isaret STABIL_ESIK kez ust uste geldiyse kabul et
            if len(son_tahminler) == STABIL_ESIK and len(set(son_tahminler)) == 1:
                isaret_adi = sinif_isimleri[idx]
                gosterilen_isaret = isaret_adi
                gosterilen_guven = guven

                simdi = time.time()
                if (isaret_adi != son_sesli_isaret) or (simdi - son_sesli_zaman >= SESLI_BEKLEME):
                    seslendir(f"{isaret_adi} ")
                    son_sesli_isaret = isaret_adi
                    son_sesli_zaman = simdi
        else:
            son_tahminler.clear()
            gosterilen_isaret = "Bekleniyor"
            gosterilen_guven = 0.0

    # Ekran
    kare_rengi = (0, 220, 0) if gosterilen_guven >= GUVEN_ESIGI else (60, 60, 60)
    cv2.rectangle(kare, (cx-yari, cy-yari), (cx+yari, cy+yari), kare_rengi, 2)
    cv2.rectangle(kare, (0, 0), (w, 70), (0, 0, 0), -1)

    ekran = tr_duzenle(gosterilen_isaret)
    cv2.putText(kare, f"Isaret: {ekran}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    guven_rengi = (0, 220, 0) if gosterilen_guven >= GUVEN_ESIGI else (100, 100, 100)
    guven_yazi = f"Guven: {gosterilen_guven*100:.1f}%" if gosterilen_guven > 0 else "Guven: -"
    cv2.putText(kare, guven_yazi,
                (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, guven_rengi, 2)

    cv2.putText(kare, "Isareti kutuya tutun",
                (cx-85, cy+yari+22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
    cv2.putText(kare, "Q: Cikis",
                (w-90, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)

    cv2.imshow("Trafik Isareti Tanima - RYZ2002", kare)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

kamera.release()
cv2.destroyAllWindows()
pygame.mixer.quit()
print("Program sonlandirildi.")
