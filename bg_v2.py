import cv2
import numpy as np
import io
import time
from pathlib import Path
from rembg import remove, new_session

# --- НАСТРОЙКИ ---
input_dir = Path('input')
output_dir = Path('output')
BORDER_THICKNESS = 10  # Теперь это обрабатывается мгновенно

# Настройки GPU
PROVIDERS = ['CUDAExecutionProvider']
# -----------------

def process_edges_opencv(img_bytes, thickness=2):
    # 1. Декодируем
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)

    if img.shape[2] < 4:
        return img

    b, g, r, a = cv2.split(img)

    # === ИСПРАВЛЕНИЕ: ЧИСТКА МАСКИ ===
    # Превращаем всё, что хоть немного видимо (альфа > 10), в сплошной белый (255).
    # Это убирает "шум" внутри объекта, который воспринимался как дырки/края.
    _, a_clean = cv2.threshold(a, 10, 255, cv2.THRESH_BINARY)
    # =================================

    # 2. Эрозия (сжатие) применяется к ЧИСТОЙ маске
    kernel_size = thickness * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    a_eroded = cv2.erode(a_clean, kernel, iterations=1)
    
    # 3. Вычитаем: (Чистая маска) - (Сжатая маска) = Только край
    edge_mask = cv2.subtract(a_clean, a_eroded)

    # 4. Grayscale версия
    gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # 5. Смешивание
    img_bgr = img[:, :, :3]
    
    # Применяем серый цвет только там, где edge_mask белая
    mask_boolean = edge_mask > 0
    img_bgr[mask_boolean] = gray_bgr[mask_boolean]

    # 6. Собираем обратно (важно: возвращаем ОРИГИНАЛЬНЫЙ мягкий альфа-канал 'a', 
    # а не жесткий 'a_clean', чтобы внешние края картинки остались сглаженными)
    final_bgra = cv2.merge([*cv2.split(img_bgr), a])

    return final_bgra

# === ОСНОВНОЙ ЦИКЛ ===

output_dir.mkdir(parents=True, exist_ok=True)
extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
files = []
for ext in extensions:
    files.extend(input_dir.glob(ext))

print(f"Найдено файлов: {len(files)}.")
print("Инициализация модели (загрузка в GPU)...")

# Загружаем сессию ОДИН РАЗ
try:
    session = new_session("u2net", providers=PROVIDERS)
    print("GPU активен!")
except Exception as e:
    print(f"Не удалось загрузить GPU: {e}")
    session = new_session("u2net", providers=['CPUExecutionProvider'])

print(f"Начинаю обработку с OpenCV...")
start_time = time.time()

for index, file_path in enumerate(files, 1):
    loop_start = time.time()
    try:
        # Читаем
        with open(file_path, 'rb') as i:
            input_data = i.read()

        # Удаляем фон (используем session!)
        rembg_result = remove(input_data, session=session)

        # Обрабатываем края (OpenCV)
        final_image = process_edges_opencv(rembg_result, thickness=BORDER_THICKNESS)

        # Сохраняем
        output_filename = file_path.stem + ".png"
        output_path = output_dir / output_filename
        
        # cv2.imwrite сохраняет очень быстро
        cv2.imwrite(str(output_path), final_image)

        print(f"[{index}/{len(files)}] {file_path.name} -> {time.time() - loop_start:.3f} сек.")

    except Exception as e:
        print(f"ОШИБКА {file_path.name}: {e}")

total_time = time.time() - start_time
print(f"--- Все готово за {total_time:.2f} сек. ---")