from rembg import remove
from pathlib import Path
from PIL import Image, ImageFilter, ImageChops
import io

# --- НАСТРОЙКИ ---
input_dir = Path('input')    # Папка с исходниками
output_dir = Path('output')  # Папка для результатов
# Толщина края в пикселях для обесцвечивания.
# Если ореол сильный, увеличьте до 3-5. Для вашего стикера хватит 2.
BORDER_THICKNESS = 10
# -----------------

def desaturate_edges(pil_img, thickness=2):
    """
    Обесцвечивает пиксели по краю непрозрачной области изображения.
    """
    # Убеждаемся, что изображение в формате RGBA
    img_rgba = pil_img.convert("RGBA")

    # 1. Получаем альфа-канал (маску прозрачности)
    # r, g, b, a = img_rgba.split() - так короче:
    a = img_rgba.getchannel('A')

    # 2. Создаем маску краев.
    # Мы применяем фильтр "Минимум" к альфа-каналу. Это работает как эрозия,
    # сжимая белую область маски.
    # Размер фильтра должен быть нечетным (3, 5, 7...).
    filter_size = thickness * 2 + 1
    a_eroded = a.filter(ImageFilter.MinFilter(filter_size))

    # Вычитаем сжатую маску из оригинальной. Остается только разница по краям.
    edge_mask = ImageChops.subtract(a, a_eroded)

    # Усиливаем маску (необязательно, но для надежности, чтобы край был четким)
    # edge_mask = edge_mask.point(lambda p: 255 if p > 0 else 0)

    # 3. Создаем полностью обесцвеченную (градации серого) версию изображения
    # Конвертируем в 'L' (grayscale), потом обратно в 'RGB' для совместимости слоев
    img_gray_rgb = img_rgba.convert('L').convert('RGB')
    img_original_rgb = img_rgba.convert('RGB')

    # 4. Композитинг.
    # Берем пиксели из серого изображения там, где edge_mask белая,
    # и из цветного там, где edge_mask черная.
    final_rgb = Image.composite(img_gray_rgb, img_original_rgb, edge_mask)

    # 5. Возвращаем исходный альфа-канал обратно к новому RGB изображению
    final_rgba = Image.merge('RGBA', (*final_rgb.split(), a))

    return final_rgba


# === ОСНОВНОЙ ЦИКЛ ОБРАБОТКИ ===

output_dir.mkdir(parents=True, exist_ok=True)

extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
files = []
for ext in extensions:
    files.extend(input_dir.glob(ext))

print(f"Найдено изображений: {len(files)}. Начинаю обработку с обесцвечиванием краев (толщина {BORDER_THICKNESS}px).")

for index, file_path in enumerate(files, 1):
    print(f"[{index}/{len(files)}] Обработка: {file_path.name}...")

    try:
        # 1. Читаем файл в байты для rembg
        with open(file_path, 'rb') as i:
            input_data = i.read()

        # 2. Удаляем фон с помощью rembg (результат в байтах)
        rembg_output_data = remove(input_data)

        # 3. Конвертируем байты в объект Pillow Image для постобработки
        pil_image = Image.open(io.BytesIO(rembg_output_data))

        # 4. Применяем нашу функцию обесцвечивания краев
        final_image = desaturate_edges(pil_image, thickness=BORDER_THICKNESS)

        # 5. Формируем путь сохранения
        output_filename = file_path.stem + ".png"
        output_path = output_dir / output_filename

        # 6. Сохраняем результат через Pillow
        final_image.save(output_path, format='PNG')

    except Exception as e:
        print(f" ОШИБКА с файлом {file_path.name}: {e}")
        import traceback
        traceback.print_exc()

print("--- Готово! ---")