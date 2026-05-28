import numpy as np
import open3d as o3d
import os


def parse_csv_to_points(csv_file, step_mm=25, height_mm=100):
    """Конвертация CSV в 3D точки"""

    print(f"Загрузка: {csv_file}")

    if not os.path.exists(csv_file):
        print(f"Файл не найден: {csv_file}")
        return None

    all_move = []  # движение каретки (вдоль)
    all_lat = []  # поперечная (влево-вправо)
    all_vert = []  # вертикальная (высота)
    all_dist = []
    scan_count = 0

    with open(csv_file, 'r') as f:
        f.readline()

        for line in f:
            if not line.strip():
                continue

            parts = line.strip().split(',')

            distances = []
            for i in range(1, len(parts), 2):
                try:
                    dist = float(parts[i])
                    if 100 < dist < 30000:
                        distances.append(dist)
                    else:
                        distances.append(0)
                except:
                    distances.append(0)

            valid = [d for d in distances if d > 0]
            if len(valid) < 50:
                continue

            x_pos = scan_count * step_mm

            n = len(distances)
            angles_deg = np.linspace(-135, 135, n)
            angles_rad = np.radians(angles_deg)

            lateral = np.array(distances) * np.sin(angles_rad)
            vertical = height_mm + np.array(distances) * np.cos(angles_rad)

            for i in range(n):
                dist = distances[i]
                if dist <= 0:
                    continue
                all_move.append(x_pos)
                all_lat.append(lateral[i])
                all_vert.append(vertical[i])
                all_dist.append(dist)

            scan_count += 1
            if scan_count % 500 == 0:
                print(f"  Сканов: {scan_count}, Точек: {len(all_move)}")

    if scan_count == 0:
        return None

    move = np.array(all_move)
    lat = np.array(all_lat)
    vert = np.array(all_vert)
    dist = np.array(all_dist)

    print(f"\nВсего сканов: {scan_count}")
    print(f"Всего точек: {len(move)}")

    return move, lat, vert, dist


def main():
    print("=" * 70)
    print("   HOKUYO UTM-30LX-EW 3D SCANNER")
    print("   ИСПРАВЛЕННАЯ ВЕРСИЯ")
    print("=" * 70)

    csv_file = "C:/Users/ksenb/PycharmProjects/SkanerDed/Lidar.csv"

    # ПАРАМЕТРЫ (возвращаем к рабочим значениям)
    step = 30  # шаг между сканами (мм)
    height = 100  # высота лидара (мм)

    # ГЛАВНЫЙ ПАРАМЕТР - уберите сильное сжатие!
    compress_x = 40  # оптимальное значение

    print(f"\n📁 Настройки:")
    print(f"  Файл: {csv_file}")
    print(f"  Шаг: {step} мм")
    print(f"  Высота лидара: {height} мм")
    print(f"  Сжатие X: в {compress_x} раз (было 180, теперь 3)")
    print(f"\n  Оси:")
    print(f"     X (красная) = движение каретки (move)")
    print(f"     Y (зелёная) = высота (vert)")
    print(f"     Z (синяя)   = поперечная (lat)")

    # Загрузка
    print("\n[1/2] Загрузка данных...")
    result = parse_csv_to_points(csv_file, step, height)

    if result is None:
        print("Нет данных!")
        return

    move, lat, vert, distances = result

    # Сжатие оси X (теперь разумное)
    move_compressed = move / compress_x

    print(f"\n[2/2] Создание 3D модели...")

    # ФИНАЛЬНЫЕ ОСИ: X=move, Y=vert, Z=lat
    points = np.column_stack([move_compressed, vert, lat])

    # Цветовая схема (по расстоянию)
    d_min, d_max = distances.min(), distances.max()
    if d_max == d_min:
        d_max = d_min + 1
    d_norm = (distances - d_min) / (d_max - d_min)

    colors = np.zeros((len(points), 3))

    for i in range(len(points)):
        dist = d_norm[i]
        if dist < 0.2:
            colors[i] = [0.0, 0.0, 1.0]  # синий - очень близко
        elif dist < 0.4:
            colors[i] = [0.0, 0.8, 0.8]  # голубой - близко
        elif dist < 0.6:
            colors[i] = [0.3, 0.9, 0.3]  # зелёный - средне
        elif dist < 0.8:
            colors[i] = [0.9, 0.7, 0.0]  # жёлтый - далеко
        else:
            colors[i] = [0.9, 0.2, 0.0]  # оранжевый - очень далеко

    # Создание облака
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Сохраняем
    output_file = "hokuyo_3d_fixed.ply"
    o3d.io.write_point_cloud(output_file, pcd)
    print(f"\n💾 Сохранено: {output_file} ({len(points)} точек)")

    # Визуализация
    print("\n" + "=" * 70)
    print("🎮 3D ВИЗУАЛИЗАЦИЯ")
    print("=" * 70)
    print("  🌈 ЦВЕТА (расстояние до объекта):")
    print("     🔵 Синий    → очень близко (0-6м)")
    print("     🔷 Голубой  → близко (6-12м)")
    print("     🟢 Зелёный  → средне (12-18м)")
    print("     🟡 Жёлтый   → далеко (18-24м)")
    print("     🟠 Оранжевый→ очень далеко (24-30м)")
    print("=" * 70)
    print("  🖱️ Управление:")
    print("     ЛКМ + мышь → вращение")
    print("     ПКМ + мышь → перемещение")
    print("     Колёсико   → масштаб")
    print("     R → сброс камеры")
    print("     q → выход")
    print("=" * 70)

    # Настройка визуализации
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Hokuyo 3D - Fixed", width=1600, height=900)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.05, 0.05, 0.1])
    opt.point_size = 2.0

    # Добавляем координатную систему
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=500)
    vis.add_geometry(coord_frame)
    vis.add_geometry(pcd)

    # Настройка камеры
    ctrl = vis.get_view_control()
    ctrl.set_front([0, -1, -0.3])
    ctrl.set_lookat([0, 0, 500])
    ctrl.set_up([0, 0, 1])
    ctrl.set_zoom(0.85)

    vis.run()
    vis.destroy_window()

    print("\n✅ Готово!")


if __name__ == "__main__":
    main()