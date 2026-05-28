import numpy as np
import open3d as o3d
import os
import time
import threading
from collections import deque


class Realtime3DScanner:
    def __init__(self, csv_file, step_mm=25, height_mm=100, compress_x=18, update_interval=0.1):
        """
        Реализация 3D сканирования в реальном времени

        Параметры:
        - csv_file: путь к файлу с данными
        - step_mm: шаг между сканами (мм)
        - height_mm: высота лидара (мм)
        - compress_x: сжатие по оси X
        - update_interval: интервал обновления в секундах
        """
        self.csv_file = csv_file
        self.step_mm = step_mm
        self.height_mm = height_mm
        self.compress_x = compress_x
        self.update_interval = update_interval

        # Данные
        self.all_move = []
        self.all_lat = []
        self.all_vert = []
        self.all_dist = []
        self.scan_count = 0

        # Флаг для остановки потока
        self.running = True

        # Создаем облако точек
        self.pcd = o3d.geometry.PointCloud()

        # Координатная система
        self.coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=500)

        # Визуализатор
        self.vis = None

        # Файловый указатель для чтения с последней позиции
        self.file_pos = 0

        # Время последнего обновления
        self.last_update_time = time.time()

        # Кэш для быстрого обновления (опционально)
        self.update_queue = deque()

    def parse_line(self, line):
        """Парсинг одной строки CSV"""
        if not line.strip():
            return None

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
            return None

        x_pos = self.scan_count * self.step_mm

        n = len(distances)
        angles_deg = np.linspace(-135, 135, n)
        angles_rad = np.radians(angles_deg)

        lateral = np.array(distances) * np.sin(angles_rad)
        vertical = self.height_mm + np.array(distances) * np.cos(angles_rad)

        scan_points = []
        for i in range(n):
            dist = distances[i]
            if dist <= 0:
                continue
            scan_points.append({
                'move': x_pos,
                'lat': lateral[i],
                'vert': vertical[i],
                'dist': dist
            })

        return scan_points

    def read_new_data(self):
        """Чтение новых данных из файла"""
        if not os.path.exists(self.csv_file):
            return []

        new_points = []

        with open(self.csv_file, 'r') as f:
            # Перемещаемся к последней прочитанной позиции
            f.seek(self.file_pos)

            # Читаем новые строки
            lines = f.readlines()

            # Обновляем позицию
            self.file_pos = f.tell()

            # Пропускаем заголовок если файл только начали читать
            if self.scan_count == 0 and len(lines) > 0:
                # Первая строка может быть заголовком
                if 'Timestamp' in lines[0] or 'Distance' in lines[0]:
                    lines = lines[1:]
                    self.file_pos = f.tell()

            # Обрабатываем новые строки
            for line in lines:
                scan_data = self.parse_line(line)
                if scan_data:
                    self.scan_count += 1
                    for point in scan_data:
                        new_points.append(point)

        return new_points

    def update_cloud(self, new_points):
        """Обновление облака точек новыми данными"""
        if not new_points:
            return

        # Добавляем новые точки
        for point in new_points:
            self.all_move.append(point['move'])
            self.all_lat.append(point['lat'])
            self.all_vert.append(point['vert'])
            self.all_dist.append(point['dist'])

        # Конвертируем в numpy массивы
        if len(self.all_move) > 0:
            move = np.array(self.all_move)
            lat = np.array(self.all_lat)
            vert = np.array(self.all_vert)
            distances = np.array(self.all_dist)

            # Сжатие оси X
            move_compressed = move / self.compress_x

            # Создаем точки
            points = np.column_stack([move_compressed, vert, lat])

            # Обновляем облако
            self.pcd.points = o3d.utility.Vector3dVector(points)

            # Обновляем цвета
            d_min, d_max = distances.min(), distances.max()
            if d_max == d_min:
                d_max = d_min + 1
            d_norm = (distances - d_min) / (d_max - d_min)

            colors = np.zeros((len(points), 3))
            for i, dist in enumerate(d_norm):
                if dist < 0.2:
                    colors[i] = [0.0, 0.0, 1.0]
                elif dist < 0.4:
                    colors[i] = [0.0, 0.8, 0.8]
                elif dist < 0.6:
                    colors[i] = [0.3, 0.9, 0.3]
                elif dist < 0.8:
                    colors[i] = [0.9, 0.7, 0.0]
                else:
                    colors[i] = [0.9, 0.2, 0.0]

            self.pcd.colors = o3d.utility.Vector3dVector(colors)

            # Статистика
            if self.scan_count % 10 == 0:
                print(f"  Сканов: {self.scan_count}, Точек: {len(points)}")

    def update_loop(self):
        """Цикл обновления данных в фоновом потоке"""
        print("\n🔄 Запуск потока обновления данных...")

        while self.running:
            # Читаем новые данные
            new_points = self.read_new_data()

            # Обновляем облако
            if new_points:
                self.update_cloud(new_points)

                # Обновляем визуализацию
                if self.vis:
                    self.vis.update_geometry(self.pcd)

            # Ждем перед следующим обновлением
            time.sleep(self.update_interval)

    def start_visualization(self):
        """Запуск визуализации с обновлением в реальном времени"""
        print("\n" + "=" * 70)
        print("   HOKUYO UTM-30LX-EW 3D SCANNER")
        print("   РЕЖИМ РЕАЛЬНОГО ВРЕМЕНИ")
        print("=" * 70)
        print(f"\n📁 Файл: {self.csv_file}")
        print(f"📊 Обновление каждые {self.update_interval} сек")
        print(f"📐 Сжатие X: в {self.compress_x} раз")
        print(f"\n🎯 Режим работы:")
        print("   - Программа читает файл в реальном времени")
        print("   - Новые сканы добавляются по мере появления")
        print("   - Точки появляются постепенно")
        print("\n🖱️ Управление:")
        print("   ЛКМ + мышь → вращение")
        print("   ПКМ + мышь → перемещение")
        print("   Колёсико → масштаб")
        print("   R → сброс камеры")
        print("   ESC или Q → выход")
        print("=" * 70)

        # Загружаем существующие данные (если есть)
        print("\n[1/3] Загрузка существующих данных...")
        existing_points = self.read_new_data()
        if existing_points:
            self.update_cloud(existing_points)
            print(f"  Загружено {self.scan_count} сканов")

        # Создаем окно визуализации
        print("\n[2/3] Запуск визуализации...")
        self.vis = o3d.visualization.Visualizer()
        self.vis.create_window(window_name="Hokuyo 3D - Realtime Scanner",
                               width=1600, height=900)

        # Настройки рендеринга
        opt = self.vis.get_render_option()
        opt.background_color = np.array([0.05, 0.05, 0.1])
        opt.point_size = 2.0

        # Добавляем геометрию
        self.vis.add_geometry(self.pcd)
        self.vis.add_geometry(self.coord_frame)

        # Настройка камеры
        ctrl = self.vis.get_view_control()
        ctrl.set_front([0, -1, -0.3])
        ctrl.set_lookat([0, 0, 500])
        ctrl.set_up([0, 0, 1])
        ctrl.set_zoom(0.85)

        # Запускаем фоновый поток для обновления данных
        print("\n[3/3] Запуск потока обновления...")
        update_thread = threading.Thread(target=self.update_loop, daemon=True)
        update_thread.start()

        print("\n✅ Готово! Ожидание новых данных...")
        print("   (Для теста можно добавлять строки в файл вручную)\n")

        # Основной цикл визуализации
        try:
            while self.running:
                self.vis.poll_events()
                self.vis.update_renderer()
                time.sleep(0.01)

                # Проверяем, не закрыли ли окно
                try:
                    if not self.vis.poll_events():
                        break
                except:
                    break
        except KeyboardInterrupt:
            print("\n\n⏹️ Остановка по запросу пользователя...")
        finally:
            self.running = False
            self.vis.destroy_window()
            print("\n✅ Программа завершена!")


def main():
    # ПАРАМЕТРЫ (можно менять)
    csv_file = "C:/Users/ksenb/PycharmProjects/SkanerDed/Lidar1.csv"

    # Создаем и запускаем сканер реального времени
    scanner = Realtime3DScanner(
        csv_file=csv_file,
        step_mm=30,  # шаг между сканами (мм)
        height_mm=100,  # высота лидара (мм)
        compress_x=18,  # сжатие по оси X
        update_interval=0.5  # проверка новых данных каждые 0.5 сек
    )

    scanner.start_visualization()


if __name__ == "__main__":
    main()