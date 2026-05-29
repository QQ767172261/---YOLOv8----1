基于深度学习YOLOv8的无人机滑坡检测系统
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1022b638f3514611abac6eef4a985dab.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5c8de477e5cd4b2087340175a1065750.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5cf8de2a6b8d47e99a2c8632cd509037.png)


---

### **无人机滑坡检测数据集（YOLO格式）**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机滑坡检测数据集 |
| **图像总数** | 2,000 张 |
| **数据来源** | 无人机航拍图像 |
| **应用场景** | 自然灾害监测、地质灾害识别、应急响应等 |
| **任务类型** | 目标检测（单类检测） |
| **类别数量** | 1 类 |
| **类别名称** | `landslide`（滑坡） |
| **标注格式** | YOLO `.txt` 格式（每张图像对应一个标签文件） |
| **数据划分** | 已预先划分好训练集、验证集（或测试集） |
| **使用说明** | 可直接用于 YOLO 系列模型（如 YOLOv5、YOLOv8 等）训练与推理 |

---



---

### **标签格式说明**

- **格式类型**：YOLO 格式（归一化坐标）
- **每行内容**：`class_id center_x center_y w h`
- **class_id**：`0`（对应类别 `landslide`）
- **文件命名**：与图像文件同名，扩展名为 `.txt`

---


--- 

> 📌 适用于滑坡识别、遥感图像分析、灾害应急AI系统等应用。

构建基于YOLOv8的滑坡检测系统是一个综合性的项目，涉及到模型训练、界面设计和功能实现等多个方面。根据你的描述，我将为你提供一个详细的代码框架和步骤指南，帮助你构建这个系统。

### 1. 环境配置

确保你的开发环境已经安装了必要的库和工具：

```bash
conda create -n landslide-detect python=3.9
conda activate landslide-detect
pip install opencv-python PyQt5 ultralytics torch==1.9.0 torchvision torchaudio
```

### 2. 数据集准备

假设tx同学你的数据集已经准备好，并且按照YOLO格式组织好，如下所示：

```
datasets/
└── landslide/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml
```

`data.yaml` 文件内容如下：

```yaml
train: ../datasets/landslide/images/train
val: ../datasets/landslide/images/val

nc: 1
names: ['landslide']
```

### 3. 模型训练（如果需要重新训练）

如果你需要重新训练模型，可以使用以下代码：

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8m.pt')  # 使用预训练模型

results = model.train(
    data='datasets/landslide/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='landslide_yolov8m',
    device='cuda'
)
```

### 4. UI界面设计

使用PyQt5设计UI界面，以下是简化版的UI代码：

```python
# ui_main.py
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QComboBox, QLineEdit, QCheckBox, QTextEdit, QTableWidget, QTableWidgetItem
from PyQt5.QtGui import QPixmap
import cv2
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的滑坡检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('runs/landslide_yolov8m/weights/best.pt')

        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.confidence_input = QLineEdit(self)
        self.confidence_input.setText("0.25")
        layout.addWidget(self.confidence_input)

        self.iou_input = QLineEdit(self)
        self.iou_input.setText("0.45")
        layout.addWidget(self.iou_input)

        self.show_labels_checkbox = QCheckBox("显示标签名称与置信度", self)
        layout.addWidget(self.show_labels_checkbox)

        self.show_original_checkbox = QCheckBox("显示原图", self)
        layout.addWidget(self.show_original_checkbox)

        self.model_combo = QComboBox(self)
        self.model_combo.addItem("landslide_yolov8m")
        layout.addWidget(self.model_combo)

        self.open_image_button = QPushButton("打开图片", self)
        self.open_image_button.clicked.connect(self.open_image)
        layout.addWidget(self.open_image_button)

        self.open_folder_button = QPushButton("打开文件夹", self)
        self.open_folder_button.clicked.connect(self.open_folder)
        layout.addWidget(self.open_folder_button)

        self.open_video_button = QPushButton("打开视频", self)
        self.open_video_button.clicked.connect(self.open_video)
        layout.addWidget(self.open_video_button)

        self.open_camera_button = QPushButton("打开摄像头", self)
        self.open_camera_button.clicked.connect(self.open_camera)
        layout.addWidget(self.open_camera_button)

        self.save_button = QPushButton("保存", self)
        self.save_button.clicked.connect(self.save_results)
        layout.addWidget(self.save_button)

        self.table_widget = QTableWidget(self)
        self.table_widget.setColumnCount(4)
        self.table_widget.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度"])
        layout.addWidget(self.table_widget)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg)")
        if file_name:
            results = self.model(file_name, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
            annotated_frame = results[0].plot()
            cv2.imwrite("annotated.jpg", annotated_frame)
            pixmap = QPixmap("annotated.jpg")
            self.image_label.setPixmap(pixmap)

            self.update_table(results)

    def update_table(self, results):
        self.table_widget.setRowCount(len(results))
        for i, result in enumerate(results):
            item = QTableWidgetItem(str(i + 1))
            self.table_widget.setItem(i, 0, item)

            item = QTableWidgetItem(result.path)
            self.table_widget.setItem(i, 1, item)

            item = QTableWidgetItem("滑坡")
            self.table_widget.setItem(i, 2, item)

            item = QTableWidgetItem(f"{result.conf:.2f}")
            self.table_widget.setItem(i, 3, item)

    def open_folder(self):
        folder_name = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder_name:
            pass  # 批量处理逻辑

    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_name:
            cap = cv2.VideoCapture(file_name)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model(frame, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
                annotated_frame = results[0].plot()

                cv2.imshow('Landslide Detection', annotated_frame)
                if cv2.waitKey(1) == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()

    def open_camera(self):
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
            annotated_frame = results[0].plot()

            cv2.imshow('Landslide Detection', annotated_frame)
            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def save_results(self):
        pass  # 保存结果逻辑

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 5. 运行项目

运行 `ui_main.py` 即可启动滑坡检测系统。

```bash
python ui_main.py
```

根据你提供的项目结构和需求，我将为你提供一个更详细的代码示例，涵盖从模型加载、UI设计到功能实现的各个方面。以下是各个关键部分的详细代码：

### 1. 主程序入口 (`MainProgram.py`)

这是项目的主入口文件，负责初始化界面和启动应用程序。

```python
# MainProgram.py
import sys
from PyQt5.QtWidgets import QApplication
from UIProgram.main_window import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 2. 主窗口类 (`UIProgram/main_window.py`)

这个文件定义了主窗口类，包含了所有的UI元素和事件处理逻辑。

```python
# UIProgram/main_window.py
import os
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QComboBox, QLineEdit, QCheckBox, QTextEdit, QTableWidget, QTableWidgetItem
from PyQt5.QtGui import QPixmap
import cv2
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的滑坡检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('models/best.pt')  # 加载训练好的模型

        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.confidence_input = QLineEdit(self)
        self.confidence_input.setText("0.25")
        layout.addWidget(self.confidence_input)

        self.iou_input = QLineEdit(self)
        self.iou_input.setText("0.45")
        layout.addWidget(self.iou_input)

        self.show_labels_checkbox = QCheckBox("显示标签名称与置信度", self)
        layout.addWidget(self.show_labels_checkbox)

        self.show_original_checkbox = QCheckBox("显示原图", self)
        layout.addWidget(self.show_original_checkbox)

        self.model_combo = QComboBox(self)
        self.model_combo.addItem("landslide_yolov8m")
        layout.addWidget(self.model_combo)

        self.open_image_button = QPushButton("打开图片", self)
        self.open_image_button.clicked.connect(self.open_image)
        layout.addWidget(self.open_image_button)

        self.open_folder_button = QPushButton("打开文件夹", self)
        self.open_folder_button.clicked.connect(self.open_folder)
        layout.addWidget(self.open_folder_button)

        self.open_video_button = QPushButton("打开视频", self)
        self.open_video_button.clicked.connect(self.open_video)
        layout.addWidget(self.open_video_button)

        self.open_camera_button = QPushButton("打开摄像头", self)
        self.open_camera_button.clicked.connect(self.open_camera)
        layout.addWidget(self.open_camera_button)

        self.save_button = QPushButton("保存", self)
        self.save_button.clicked.connect(self.save_results)
        layout.addWidget(self.save_button)

        self.table_widget = QTableWidget(self)
        self.table_widget.setColumnCount(4)
        self.table_widget.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度"])
        layout.addWidget(self.table_widget)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

    def open_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg)")
        if file_name:
            results = self.model(file_name, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
            annotated_frame = results[0].plot()
            cv2.imwrite("annotated.jpg", annotated_frame)
            pixmap = QPixmap("annotated.jpg")
            self.image_label.setPixmap(pixmap)

            self.update_table(results)

    def update_table(self, results):
        self.table_widget.setRowCount(len(results))
        for i, result in enumerate(results):
            item = QTableWidgetItem(str(i + 1))
            self.table_widget.setItem(i, 0, item)

            item = QTableWidgetItem(result.path)
            self.table_widget.setItem(i, 1, item)

            item = QTableWidgetItem("滑坡")
            self.table_widget.setItem(i, 2, item)

            item = QTableWidgetItem(f"{result.conf:.2f}")
            self.table_widget.setItem(i, 3, item)

    def open_folder(self):
        folder_name = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if folder_name:
            pass  # 批量处理逻辑

    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_name:
            cap = cv2.VideoCapture(file_name)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = self.model(frame, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
                annotated_frame = results[0].plot()

                cv2.imshow('Landslide Detection', annotated_frame)
                if cv2.waitKey(1) == ord('q'):
                    break

            cap.release()
            cv2.destroyAllWindows()

    def open_camera(self):
        cap = cv2.VideoCapture(0)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, conf=float(self.confidence_input.text()), iou=float(self.iou_input.text()))
            annotated_frame = results[0].plot()

            cv2.imshow('Landslide Detection', annotated_frame)
            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

    def save_results(self):
        pass  # 保存结果逻辑
```

### 3. 配置文件 (`Config/config.py`)

配置文件用于存储一些常量和配置信息。

```python
# Config/config.py
DATASET_PATH = 'datasets/landslide'
MODEL_PATH = 'models/best.pt'
SAVE_DIR = 'save_data'
```

### 4. 模型训练脚本 (`train.py`)

如果你需要重新训练模型，可以使用以下脚本。

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8m.pt')  # 使用预训练模型

results = model.train(
    data='datasets/landslide/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='landslide_yolov8m',
    device='cuda'
)
```

### 5. 环境依赖列表 (`requirements.txt`)

确保你的环境安装了所有必要的库。

```
opencv-python
PyQt5
ultralytics
torch==1.9.0
torchvision
torchaudio
```

### 6. 运行项目

确保所有文件和目录按照你提供的结构组织好，然后运行 `MainProgram.py` 启动应用程序。

```bash
python MainProgram.py
```


