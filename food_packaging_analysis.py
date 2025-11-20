import sys
import os
import json
import cv2
import numpy as np
import requests
import re
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QLabel, QPushButton, QFileDialog,
                               QTextEdit, QProgressBar, QTabWidget, QMessageBox,
                               QSplitter, QListWidget, QListWidgetItem, QFrame,
                               QDialog, QLineEdit, QFormLayout, QGroupBox,  QToolButton,
                               QStatusBar, QToolBar, QTableWidget, QTableWidgetItem,
                               QHeaderView, QAbstractItemView, QButtonGroup, QStackedWidget)
from PySide6.QtGui import QPixmap, QImage, QFont, QIcon, QColor, QFontDatabase, QAction
from PySide6.QtCore import Qt, QThread, Signal, QSize, QSettings
from ocr.ocr_app import OCR


class OCRThread(QThread):
    """OCR处理线程"""
    progress_updated = Signal(int)
    ocr_completed = Signal(list)
    error_occurred = Signal(str)

    def __init__(self, image_paths):
        super().__init__()
        self.image_paths = image_paths
        self.ocr = OCR()

    def run(self):
        try:
            results = []
            total = len(self.image_paths)
            for i, path in enumerate(self.image_paths):
                # 读取图像
                image = cv2.imread(path)
                if image is None:
                    self.error_occurred.emit(f"无法读取图像: {path}")
                    continue

                # 预处理图像（灰度转换、对比度增强、锐化）
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                enhanced = clahe.apply(gray)
                kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
                sharpened = cv2.filter2D(enhanced, -1, kernel)

                # OCR识别
                ocr_result, _ = self.ocr(sharpened)
                # 提取文本
                text = "\n".join([line[1] for line in ocr_result])
                results.append({
                    "path": path,
                    "text": text,
                    "ocr_result": ocr_result
                })

                # 更新进度
                self.progress_updated.emit(int((i + 1) / total * 100))

            self.ocr_completed.emit(results)
        except Exception as e:
            self.error_occurred.emit(f"OCR处理错误: {str(e)}")


class AnalysisThread(QThread):
    """大模型分析线程"""
    progress_updated = Signal(int)
    analysis_completed = Signal(str)
    error_occurred = Signal(str)

    def __init__(self, api_url, api_key, model_name, ocr_results):
        super().__init__()
        self.api_url = api_url
        self.api_key = api_key
        self.model_name = model_name
        self.ocr_results = ocr_results

    def run(self):
        try:
            # 合并所有OCR结果文本
            all_text = "\n\n".join([result["text"] for result in self.ocr_results])

            # 准备提示词
            prompt = f"""你是一个专业的食品配料营养分析专家，同时也是食品安全领域的权威人士。请根据以下从食品包装上提取的文本信息，从安全和营养双重维度进行深度分析，并为普通消费者提供易理解的总结和建议。分析时请重点关注食品安全相关内容，如成分是否符合国家食品安全标准、潜在的安全风险等。
                    文本内容:
                    {all_text}
                    请提供以下内容：
                    首先给出一个总的营养和安全等级。
                    
                    然后根据以下要求，给出一个简明扼要的内容，不要太啰嗦，是给用户看的。
                    1.营养成分总结：详细列出卡路里、脂肪（饱和脂肪、反式脂肪）、糖（添加糖、游离糖）、钠、蛋白质、膳食纤维等主要成分的含量，并结合《中国居民膳食营养素参考摄入量》，判断这些成分的含量是否过高或过低，对健康可能产生的影响。
                    2.成分列表分析：仔细筛查是否含有常见过敏原，如牛奶、鸡蛋、花生、坚果、鱼类、贝类、大豆、小麦等；识别是否存在人工添加剂（如人工合成色素、防腐剂、甜味剂等），说明这些添加剂的作用及长期大量摄入可能带来的健康风险，特别是对儿童的影响；检查成分中是否存在可能违规添加或禁用的物质，对比国家食品安全标准进行说明。
                    3.该食品的优点和缺点：优点从营养丰富度、食材天然性、是否符合特定饮食需求（如低脂、低糖等）等方面阐述；缺点着重从安全隐患、营养不均衡、高风险成分等角度分析。
                    4.适合食用的人群和食用建议：根据营养成分和安全风险，明确适合的人群，如健康人群、特定疾病患者（如糖尿病、高血压等其它疾病）、健身人群、老人、儿童等，特别是对儿童的建议；给出具体食用建议，包括每日适宜摄入量、搭配建议、避免与哪些食物同时食用以降低安全风险等。
                    5.其他相关的健康信息：补充食品的保质期和储存条件对食品安全的影响，若食品存在特定的食品安全争议或注意事项，也需进行说明。
                    请确保语言简洁明了，避免使用过于专业的术语，多使用生活实例和通俗易懂的表达，让普通消费者能够轻松理解。

                    注意：
                    如果用户提供的文本内容不是关于食品的信息，请返回'不是食品相关信息，请提供食品的相关内容。'
                    """

            # 调用DeepSeek API
            self.progress_updated.emit(30)

            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }

            data = {
                "model": self.model_name,
                "messages": [
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.2,
                "max_tokens": 2000
            }

            self.progress_updated.emit(60)

            response = requests.post(
                self.api_url,
                headers=headers,
                data=json.dumps(data)
            )

            self.progress_updated.emit(90)

            if response.status_code == 200:
                result = response.json()
                analysis = result["choices"][0]["message"]["content"]
                self.analysis_completed.emit(analysis)
            else:
                self.error_occurred.emit(f"API请求失败: {response.status_code} - {response.text}")

            self.progress_updated.emit(100)
        except Exception as e:
            self.error_occurred.emit(f"分析过程错误: {str(e)}")


class SettingsDialog(QDialog):
    """设置对话框"""

    def __init__(self, parent=None, api_url="", api_key="", model_name=""):
        super().__init__(parent)
        self.setWindowTitle("设置")
        self.setMinimumWidth(500)
        self.setWindowIcon(QIcon(":/icons/settings.png"))

        # 设置对话框样式
        self.setStyleSheet("""
            QDialog {
                background-color: #f5f7fa;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #2c3e50;
            }
            QLineEdit {
                padding: 8px;
                border: 1px solid #ddd;
                border-radius: 4px;
                background-color: white;
            }
            QLineEdit:focus {
                border: 2px solid #3498db;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1e6ba8;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)

        # 标题
        title_label = QLabel("API 设置")
        title_label.setFont(QFont("Arial", 16, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50; margin-bottom: 10px;")
        layout.addWidget(title_label)

        # API设置组
        api_group = QGroupBox("连接设置")
        api_layout = QFormLayout()

        self.api_url_input = QLineEdit(api_url)
        self.api_key_input = QLineEdit(api_key)
        self.api_key_input.setEchoMode(QLineEdit.Password)
        self.model_name_input = QLineEdit(model_name)

        api_layout.addRow("API URL:", self.api_url_input)
        api_layout.addRow("API 密钥:", self.api_key_input)
        api_layout.addRow("模型名称:", self.model_name_input)

        api_group.setLayout(api_layout)
        layout.addWidget(api_group)

        # 按钮
        button_layout = QHBoxLayout()
        button_layout.addStretch()

        self.save_button = QPushButton("保存")
        self.save_button.clicked.connect(self.accept)
        self.cancel_button = QPushButton("取消")
        self.cancel_button.clicked.connect(self.reject)

        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    def get_settings(self):
        return {
            "api_url": self.api_url_input.text().strip(),
            "api_key": self.api_key_input.text().strip(),
            "model_name": self.model_name_input.text().strip()
        }


class ImagePreviewWidget(QListWidget):
    """自定义图片预览控件"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setViewMode(QListWidget.IconMode)
        self.setIconSize(QSize(180, 180))
        self.setResizeMode(QListWidget.Adjust)
        self.setSpacing(15)
        self.setDragEnabled(False)

        # 设置样式
        self.setStyleSheet("""
            QListWidget {
                background-color: #f8f9fa;
                border: 1px solid #e1e4e8;
                border-radius: 8px;
                outline: none;
            }
            QListWidget::item {
                background-color: white;
                border: 1px solid #e1e4e8;
                border-radius: 8px;
                padding: 5px;
                margin: 5px;
            }
            QListWidget::item:hover {
                border: 2px solid #3498db;
            }
            QListWidget::item:selected {
                border: 2px solid #2980b9;
                background-color: #e3f2fd;
            }
        """)


class AnalysisTableWidget(QTableWidget):
    """自定义分析结果表格控件"""

    def __init__(self, parent=None):
        super().__init__(parent)

        # 设置表格基本属性
        self.setColumnCount(4)
        self.setHorizontalHeaderLabels(["评估项目", "关键信息", "风险等级", "建议"])

        # 设置表格样式
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().setVisible(False)
        self.setWordWrap(True)  # 启用自动换行

        # 设置样式
        self.setStyleSheet("""
            QTableWidget {
                background-color: white;
                border: 1px solid #e1e4e8;
                border-radius: 8px;
                gridline-color: #e1e4e8;
                selection-background-color: #e3f2fd;
            }
            QTableWidget::item {
                padding: 8px;
                border-bottom: 1px solid #e1e4e8;
            }
            QHeaderView::section {
                background-color: #f5f7fa;
                padding: 8px;
                border: none;
                border-right: 1px solid #e1e4e8;
                border-bottom: 1px solid #e1e4e8;
                font-weight: bold;
                color: #2c3e50;
            }
            QHeaderView::section:first {
                border-top-left-radius: 8px;
            }
            QHeaderView::section:last {
                border-top-right-radius: 8px;
                border-right: none;
            }
        """)

    def parse_analysis_to_table(self, analysis_text):
        """将分析结果解析为表格形式"""
        self.setRowCount(0)

        # 如果不是食品相关信息
        if "不是食品相关信息" in analysis_text:
            self.insertRow(0)
            self.setItem(0, 0, QTableWidgetItem("错误"))
            self.setItem(0, 1, QTableWidgetItem("不是食品相关信息，请提供食品的相关内容。"))
            self.setItem(0, 2, QTableWidgetItem("N/A"))
            self.setItem(0, 3, QTableWidgetItem("请重新选择食品包装图片"))
            self.resizeRowsToContents()
            return

        # 提取精简要点
        key_points = self.extract_concise_points(analysis_text)

        # 填充表格
        for point in key_points:
            row = self.rowCount()
            self.insertRow(row)

            # 评估项目
            item_widget = QTableWidgetItem(point["category"])
            item_widget.setFont(QFont("Arial", 10, QFont.Bold))
            self.setItem(row, 0, item_widget)

            # 关键信息
            content_item = QTableWidgetItem(point["content"])
            content_item.setToolTip(point["content"])  # 设置工具提示，显示完整内容
            self.setItem(row, 1, content_item)

            # 风险等级
            risk_level = point["risk"]
            risk_item = QTableWidgetItem(risk_level)
            # 根据风险等级设置不同的颜色
            if risk_level == "高":
                risk_item.setBackground(QColor("#ffebee"))
                risk_item.setForeground(QColor("#c62828"))
            elif risk_level == "中":
                risk_item.setBackground(QColor("#fff8e1"))
                risk_item.setForeground(QColor("#f57c00"))
            else:  # 低
                risk_item.setBackground(QColor("#e8f5e9"))
                risk_item.setForeground(QColor("#2e7d32"))
            self.setItem(row, 2, risk_item)

            # 建议
            suggestion_item = QTableWidgetItem(point["suggestion"])
            self.setItem(row, 3, suggestion_item)

        # 如果表格仍然为空，添加一个默认行
        if self.rowCount() == 0:
            self.insertRow(0)
            self.setItem(0, 0, QTableWidgetItem("分析结果"))
            content = analysis_text[:100] + "..." if len(analysis_text) > 100 else analysis_text
            self.setItem(0, 1, QTableWidgetItem(content))
            self.setItem(0, 2, QTableWidgetItem("低"))
            self.setItem(0, 3, QTableWidgetItem("请参考详细内容"))

        # 调整行高
        self.resizeRowsToContents()

    def extract_concise_points(self, analysis_text):
        """从分析文本中提取精简要点"""
        key_points = []

        # 1. 首先提取总体评估
        overall_assessment = self.extract_overall_assessment(analysis_text)
        if overall_assessment:
            key_points.append(overall_assessment)

        # 2. 提取营养成分要点
        nutrition_points = self.extract_nutrition_points(analysis_text)
        key_points.extend(nutrition_points)

        # 3. 提取成分安全要点
        ingredient_points = self.extract_ingredient_points(analysis_text)
        key_points.extend(ingredient_points)

        # 4. 提取优缺点要点
        pros_cons_points = self.extract_pros_cons_points(analysis_text)
        key_points.extend(pros_cons_points)

        # 5. 提取适用人群要点
        population_points = self.extract_population_points(analysis_text)
        key_points.extend(population_points)

        # 限制要点数量，最多显示10个
        return key_points[:10]

    def extract_overall_assessment(self, text):
        """提取总体评估"""
        # 查找总体评估的关键词
        patterns = [
            r'总体来说|总的来说|总体评估|综合评价',
            r'该食品|这款食品|此食品',
            r'安全性|营养价值|健康影响'
        ]

        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            for pattern in patterns:
                if pattern in line and len(line) < 100:
                    return {
                        "category": "总体评估",
                        "content": self.clean_text(line),
                        "risk": self.assess_risk_level(line),
                        "suggestion": "请参考详细分析"
                    }

        return None

    def extract_nutrition_points(self, text):
        """提取营养成分要点"""
        points = []
        nutrition_keywords = [
            "卡路里", "热量", "脂肪", "饱和脂肪", "反式脂肪",
            "糖", "添加糖", "钠", "盐", "蛋白质", "膳食纤维"
        ]

        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if any(keyword in line for keyword in nutrition_keywords) and len(line) < 80:
                # 提取关键营养素
                for keyword in nutrition_keywords:
                    if keyword in line:
                        points.append({
                            "category": f"营养-{keyword}",
                            "content": self.clean_text(line),
                            "risk": self.assess_risk_level(line),
                            "suggestion": self.get_nutrition_suggestion(keyword)
                        })
                        break

        return points

    def extract_ingredient_points(self, text):
        """提取成分安全要点"""
        points = []
        ingredient_keywords = [
            "过敏原", "添加剂", "防腐剂", "色素", "甜味剂",
            "人工", "合成", "禁用", "违规"
        ]

        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if any(keyword in line for keyword in ingredient_keywords) and len(line) < 80:
                # 提取关键成分信息
                for keyword in ingredient_keywords:
                    if keyword in line:
                        points.append({
                            "category": f"成分-{keyword}",
                            "content": self.clean_text(line),
                            "risk": self.assess_risk_level(line),
                            "suggestion": self.get_ingredient_suggestion(keyword)
                        })
                        break

        return points

    def extract_pros_cons_points(self, text):
        """提取优缺点要点"""
        points = []

        # 查找优点
        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if ("优点" in line or "优势" in line) and len(line) < 80:
                points.append({
                    "category": "优点",
                    "content": self.clean_text(line),
                    "risk": "低",
                    "suggestion": "可作为健康饮食选择"
                })

        # 查找缺点
        for line in lines:
            line = line.strip()
            if ("缺点" in line or "不足" in line or "问题" in line) and len(line) < 80:
                points.append({
                    "category": "缺点",
                    "content": self.clean_text(line),
                    "risk": self.assess_risk_level(line),
                    "suggestion": "注意适量食用"
                })

        return points

    def extract_population_points(self, text):
        """提取适用人群要点"""
        points = []
        population_keywords = [
            "儿童", "孕妇", "老人", "糖尿病", "高血压",
            "健身", "减肥", "健康人群"
        ]

        lines = text.split('\n')
        for line in lines:
            line = line.strip()
            if any(keyword in line for keyword in population_keywords) and len(line) < 80:
                # 提取关键人群信息
                for keyword in population_keywords:
                    if keyword in line:
                        points.append({
                            "category": f"人群-{keyword}",
                            "content": self.clean_text(line),
                            "risk": self.assess_risk_level(line),
                            "suggestion": "根据个人情况选择"
                        })
                        break

        return points

    def clean_text(self, text):
        """清理文本，去除冗余信息"""
        # 去除常见的冗余词汇
        redundant_words = [
            "该食品", "这款食品", "此食品", "这个产品",
            "需要注意的是", "值得注意的是", "一般来说",
            "根据", "结合", "考虑到", "从...来看"
        ]

        cleaned = text
        for word in redundant_words:
            cleaned = cleaned.replace(word, "")

        # 去除多余空格
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        return cleaned

    def assess_risk_level(self, content):
        """根据内容评估风险等级"""
        content_lower = content.lower()

        # 高风险关键词
        high_risk_keywords = ["高", "超标", "过量", "危害", "危险", "致癌", "有毒", "禁用", "违规", "反式脂肪", "高钠", "高糖", "不建议", "避免"]

        # 中风险关键词
        medium_risk_keywords = ["注意", "适量", "限制", "添加剂", "过敏原", "防腐剂", "色素", "甜味剂", "谨慎", "控制"]

        # 检查高风险关键词
        for keyword in high_risk_keywords:
            if keyword in content_lower:
                return "高"

        # 检查中风险关键词
        for keyword in medium_risk_keywords:
            if keyword in content_lower:
                return "中"

        return "低"

    def get_nutrition_suggestion(self, nutrient):
        """获取营养素相关建议"""
        suggestions = {
            "卡路里": "控制总热量摄入",
            "热量": "控制总热量摄入",
            "脂肪": "选择低脂肪食品",
            "饱和脂肪": "减少饱和脂肪摄入",
            "反式脂肪": "避免反式脂肪",
            "糖": "减少添加糖摄入",
            "添加糖": "减少添加糖摄入",
            "钠": "控制钠盐摄入",
            "盐": "控制钠盐摄入",
            "蛋白质": "适量补充蛋白质",
            "膳食纤维": "增加膳食纤维摄入"
        }
        return suggestions.get(nutrient, "注意营养均衡")

    def get_ingredient_suggestion(self, ingredient):
        """获取成分相关建议"""
        suggestions = {
            "过敏原": "注意过敏原标识",
            "添加剂": "选择添加剂少的产品",
            "防腐剂": "选择天然防腐剂",
            "色素": "选择天然色素",
            "甜味剂": "减少人工甜味剂",
            "人工": "选择天然成分",
            "合成": "避免合成添加剂",
            "禁用": "避免禁用成分",
            "违规": "避免违规添加"
        }
        return suggestions.get(ingredient, "注意成分安全")


class FoodPackagingAnalysisTool(QMainWindow):
    """番石榴食品配料营养安全分析工具主窗口"""

    def __init__(self):
        super().__init__()
        self.settings = QSettings("FoodPackagingAnalysis", "Settings")
        self.api_url = self.settings.value("api_url", "https://api.deepseek.com/v1/chat/completions")
        self.api_key = self.settings.value("api_key", "")
        self.model_name = self.settings.value("model_name", "deepseek-chat")
        self.ocr_results = []
        self.analysis_result = ""

        self.init_ui()
        self.setup_animations()

    def init_ui(self):
        # 设置窗口标题和大小
        self.setWindowTitle("番石榴食品配料营养安全分析工具")
        self.setMinimumSize(1200, 800)

        # 设置应用图标
        self.setWindowIcon(QIcon(":/icons/app_icon.png"))

        # 设置整体样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f7fa;
            }
            QWidget {
                font-family: "Segoe UI", Arial, sans-serif;
                color: #2c3e50;
            }
            QLabel {
                color: #2c3e50;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #1e6ba8;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
                color: #ecf0f1;
            }
            QToolButton {
                background-color: #3498db;
                color: white;
                border: none;
                padding: 8px;
                border-radius: 6px;
                font-weight: bold;
            }
            QToolButton:hover {
                background-color: #2980b9;
            }
            QToolButton:checked {
                background-color: #1e6ba8;
            }
            QTextEdit {
                border: 1px solid #e1e4e8;
                border-radius: 8px;
                padding: 15px;
                font-size: 14px;
                background-color: white;
                line-height: 1.5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #e1e4e8;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
                color: #2c3e50;
            }
            QProgressBar {
                border: 1px solid #e1e4e8;
                border-radius: 6px;
                text-align: center;
                height: 20px;
                background-color: #ecf0f1;
            }
            QProgressBar::chunk {
                background-color: #3498db;
                border-radius: 5px;
            }
            QTabWidget::pane {
                border: 1px solid #e1e4e8;
                border-radius: 8px;
                background-color: white;
            }
            QTabBar::tab {
                background-color: #ecf0f1;
                border: 1px solid #e1e4e8;
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                padding: 10px 20px;
                margin-right: 2px;
                font-weight: bold;
            }
            QTabBar::tab:selected {
                background-color: white;
                color: #3498db;
            }
            QMenuBar {
                background-color: #2c3e50;
                color: white;
                font-size: 14px;
            }
            QMenuBar::item {
                background-color: transparent;
                padding: 8px 12px;
            }
            QMenuBar::item:selected {
                background-color: #34495e;
            }
            QMenu {
                background-color: white;
                color: #2c3e50;
                border: 1px solid #e1e4e8;
            }
            QMenu::item:selected {
                background-color: #3498db;
                color: white;
            }
            QToolBar {
                background-color: #3498db;
                border: none;
                spacing: 5px;
                padding: 5px;
            }
            QToolBar QToolButton {
                background-color: transparent;
                border: none;
                padding: 5px;
                border-radius: 4px;
                color: white;
            }
            QToolBar QToolButton:hover {
                background-color: rgba(255, 255, 255, 0.2);
            }
            QStatusBar {
                background-color: #34495e;
                color: white;
                font-size: 12px;
            }
        """)

        # 创建菜单栏
        menubar = self.menuBar()

        # 文件菜单
        file_menu = menubar.addMenu("文件")
        open_action = QAction("打开图片", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.select_images)
        file_menu.addAction(open_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 设置菜单
        settings_menu = menubar.addMenu("设置")
        settings_action = QAction("API设置", self)
        settings_action.triggered.connect(self.open_settings)
        settings_menu.addAction(settings_action)

        # 帮助菜单
        help_menu = menubar.addMenu("帮助")
        help_action = QAction("使用帮助", self)
        help_action.triggered.connect(self.show_help)
        help_menu.addAction(help_action)

        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

        # 创建工具栏
        toolbar = QToolBar()
        self.addToolBar(toolbar)

        # 添加工具按钮
        select_action = QAction(QIcon(":/icons/open.png"), "选择图片", self)
        select_action.triggered.connect(self.select_images)
        toolbar.addAction(select_action)

        analyze_action = QAction(QIcon(":/icons/analyze.png"), "分析营养成分", self)
        analyze_action.triggered.connect(self.perform_analysis)
        toolbar.addAction(analyze_action)

        toolbar.addSeparator()

        settings_action = QAction(QIcon(":/icons/settings.png"), "设置", self)
        settings_action.triggered.connect(self.open_settings)
        toolbar.addAction(settings_action)

        # 创建中央部件和布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)

        # 创建顶部标题区域
        header_widget = QWidget()
        header_layout = QHBoxLayout(header_widget)
        header_layout.setContentsMargins(0, 0, 0, 0)

        # 添加应用图标和标题
        app_icon = QLabel()
        app_icon.setPixmap(QPixmap(":/icons/app_icon.png").scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        header_layout.addWidget(app_icon)

        title_label = QLabel("番石榴食品配料营养安全分析工具")
        title_label.setFont(QFont("Arial", 24, QFont.Bold))
        title_label.setStyleSheet("color: #2c3e50;")
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        # 添加版本信息
        version_label = QLabel("")
        version_label.setStyleSheet("color: #7f8c8d; font-size: 14px;")
        header_layout.addWidget(version_label)

        main_layout.addWidget(header_widget)

        # 创建分割器
        splitter = QSplitter(Qt.Vertical)

        # 创建上部分（图片选择和预览）
        upper_widget = QWidget()
        upper_layout = QVBoxLayout(upper_widget)
        upper_layout.setContentsMargins(0, 0, 0, 0)
        upper_layout.setSpacing(15)

        # 创建操作按钮区域
        actions_widget = QWidget()
        actions_layout = QHBoxLayout(actions_widget)
        actions_layout.setContentsMargins(0, 0, 0, 0)

        self.select_button = QPushButton("选择图片")
        self.select_button.setIcon(QIcon(":/icons/open.png"))
        self.select_button.clicked.connect(self.select_images)
        self.select_button.setMinimumHeight(40)

        self.analyze_button = QPushButton("分析营养成分")
        self.analyze_button.setIcon(QIcon(":/icons/analyze.png"))
        self.analyze_button.clicked.connect(self.perform_analysis)
        self.analyze_button.setEnabled(False)
        self.analyze_button.setMinimumHeight(40)

        actions_layout.addWidget(self.select_button)
        actions_layout.addWidget(self.analyze_button)
        actions_layout.addStretch()

        upper_layout.addWidget(actions_widget)

        # 创建图片预览区域
        preview_group = QGroupBox("图片预览")
        preview_layout = QVBoxLayout(preview_group)

        # 添加提示信息
        self.image_info_label = QLabel("请选择要分析的食品包装图片")
        self.image_info_label.setStyleSheet("color: #7f8c8d; font-style: italic; padding: 10px;")
        preview_layout.addWidget(self.image_info_label)

        self.image_list = ImagePreviewWidget()
        self.image_list.itemClicked.connect(self.show_image_details)
        preview_layout.addWidget(self.image_list)

        upper_layout.addWidget(preview_group)

        # 添加到分割器
        splitter.addWidget(upper_widget)

        # 创建下部分（分析结果）
        lower_widget = QWidget()
        lower_layout = QVBoxLayout(lower_widget)
        lower_layout.setContentsMargins(0, 0, 0, 0)
        lower_layout.setSpacing(15)

        # 创建分析结果选项卡
        self.result_tabs = QTabWidget()

        # 分析结果选项卡（使用堆叠窗口实现视图切换）
        analysis_tab = QWidget()
        analysis_layout = QVBoxLayout(analysis_tab)
        analysis_layout.setContentsMargins(0, 0, 0, 0)

        # 添加分析结果标题和视图切换按钮
        result_header = QWidget()
        result_header_layout = QHBoxLayout(result_header)
        result_header_layout.setContentsMargins(0, 0, 0, 0)

        result_title = QLabel("营养分析结果")
        result_title.setFont(QFont("Arial", 16, QFont.Bold))
        result_title.setStyleSheet("color: #2c3e50;")
        result_header_layout.addWidget(result_title)

        result_header_layout.addStretch()

        # 添加视图切换按钮组
        view_button_group = QButtonGroup(self)

        self.table_view_button = QToolButton()
        self.table_view_button.setText("表格视图")
        self.table_view_button.setCheckable(True)
        self.table_view_button.setChecked(True)
        self.table_view_button.clicked.connect(self.switch_to_table_view)
        view_button_group.addButton(self.table_view_button)
        result_header_layout.addWidget(self.table_view_button)

        self.text_view_button = QToolButton()
        self.text_view_button.setText("文本视图")
        self.text_view_button.setCheckable(True)
        self.text_view_button.clicked.connect(self.switch_to_text_view)
        view_button_group.addButton(self.text_view_button)
        result_header_layout.addWidget(self.text_view_button)

        # 添加导出按钮
        self.export_button = QPushButton("导出报告")
        self.export_button.setIcon(QIcon(":/icons/export.png"))
        self.export_button.clicked.connect(self.export_report)
        self.export_button.setEnabled(False)
        result_header_layout.addWidget(self.export_button)

        analysis_layout.addWidget(result_header)

        # 创建堆叠窗口用于视图切换
        self.view_stack = QStackedWidget()

        # 创建分析结果表格
        self.analysis_table = AnalysisTableWidget()
        self.view_stack.addWidget(self.analysis_table)

        # 创建文本视图
        self.analysis_text = QTextEdit()
        self.analysis_text.setReadOnly(True)
        self.view_stack.addWidget(self.analysis_text)

        analysis_layout.addWidget(self.view_stack)

        self.result_tabs.addTab(analysis_tab, "分析结果")

        # OCR原始结果选项卡
        ocr_tab = QWidget()
        ocr_layout = QVBoxLayout(ocr_tab)

        ocr_title = QLabel("文本结果")
        ocr_title.setFont(QFont("Arial", 16, QFont.Bold))
        ocr_title.setStyleSheet("color: #2c3e50;")
        ocr_layout.addWidget(ocr_title)

        self.ocr_text = QTextEdit()
        self.ocr_text.setReadOnly(True)
        ocr_layout.addWidget(self.ocr_text)

        self.result_tabs.addTab(ocr_tab, "文本")

        lower_layout.addWidget(self.result_tabs)

        # 添加到分割器
        splitter.addWidget(lower_widget)

        # 设置分割器初始大小
        splitter.setSizes([400, 400])
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        main_layout.addWidget(splitter)

        # 创建进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.hide()
        main_layout.addWidget(self.progress_bar)

        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

    def setup_animations(self):
        """设置动画效果"""
        # 可以在这里添加各种动画效果
        pass

    def select_images(self):
        """选择图片文件"""
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFiles)
        file_dialog.setNameFilter("图像文件 (*.png *.jpg *.jpeg *.bmp)")

        if file_dialog.exec():
            self.image_paths = file_dialog.selectedFiles()
            self.status_bar.showMessage(f"已选择 {len(self.image_paths)} 张图片")

            # 更新提示信息
            self.image_info_label.setText(f"已选择 {len(self.image_paths)} 张图片，点击图片可查看详情")

            # 清空图片列表
            self.image_list.clear()

            # 添加图片到列表
            for path in self.image_paths:
                item = QListWidgetItem()
                item.setData(Qt.UserRole, path)

                # 加载并调整图片大小
                pixmap = QPixmap(path)
                scaled_pixmap = pixmap.scaled(180, 180, Qt.KeepAspectRatio, Qt.SmoothTransformation)

                item.setIcon(QIcon(scaled_pixmap))
                item.setText(os.path.basename(path))
                item.setTextAlignment(Qt.AlignHCenter)
                self.image_list.addItem(item)

            # 启用分析按钮
            self.analyze_button.setEnabled(True)

    def show_image_details(self, item):
        """显示图片详情"""
        path = item.data(Qt.UserRole)
        if path:
            # 这里可以添加显示图片详情的逻辑
            # 例如在一个弹出窗口中显示原图和OCR结果
            pass

    def open_settings(self):
        """打开设置对话框"""
        dialog = SettingsDialog(self, self.api_url, self.api_key, self.model_name)
        if dialog.exec():
            settings = dialog.get_settings()
            self.api_url = settings["api_url"]
            self.api_key = settings["api_key"]
            self.model_name = settings["model_name"]

            # 保存设置
            self.settings.setValue("api_url", self.api_url)
            self.settings.setValue("api_key", self.api_key)
            self.settings.setValue("model_name", self.model_name)

            self.status_bar.showMessage("设置已保存")

    def perform_analysis(self):
        """执行营养分析"""
        if not hasattr(self, 'image_paths') or not self.image_paths:
            QMessageBox.warning(self, "警告", "请先选择图片")
            return

        if not self.api_key:
            QMessageBox.warning(self, "警告", "请先设置API密钥")
            return

        # 显示进度条
        self.progress_bar.show()
        self.progress_bar.setValue(0)

        # 禁用按钮
        self.select_button.setEnabled(False)
        self.analyze_button.setEnabled(False)
        self.export_button.setEnabled(False)

        # 清空结果
        self.ocr_results = []
        self.analysis_result = ""

        # 清空显示内容
        if hasattr(self, 'analysis_text') and self.analysis_text:
            self.analysis_text.clear()
        if hasattr(self, 'ocr_text') and self.ocr_text:
            self.ocr_text.clear()
        if hasattr(self, 'analysis_table') and self.analysis_table:
            self.analysis_table.setRowCount(0)

        # 切换到分析结果选项卡
        self.result_tabs.setCurrentIndex(0)

        # 创建并启动OCR线程
        self.ocr_thread = OCRThread(self.image_paths)
        self.ocr_thread.progress_updated.connect(self.update_progress)
        self.ocr_thread.ocr_completed.connect(self.on_ocr_completed)
        self.ocr_thread.error_occurred.connect(self.on_error)
        self.ocr_thread.start()

    def update_progress(self, value):
        """更新进度条"""
        self.progress_bar.setValue(value)

    def on_ocr_completed(self, results):
        """OCR完成回调"""
        self.ocr_results = results
        self.status_bar.showMessage(f"文本识别完成，处理了 {len(results)} 张图片")

        # 显示OCR结果
        ocr_text = ""
        for i, result in enumerate(results):
            ocr_text += f"图片 {i + 1}: {os.path.basename(result['path'])}\n"
            ocr_text += f"识别文本:\n{result['text']}\n\n"

        if hasattr(self, 'ocr_text') and self.ocr_text:
            self.ocr_text.setPlainText(ocr_text)

        # 创建并启动分析线程
        self.analysis_thread = AnalysisThread(self.api_url, self.api_key, self.model_name, self.ocr_results)
        self.analysis_thread.progress_updated.connect(self.update_progress)
        self.analysis_thread.analysis_completed.connect(self.on_analysis_completed)
        self.analysis_thread.error_occurred.connect(self.on_error)
        self.analysis_thread.start()

    def on_analysis_completed(self, analysis):
        """分析完成回调"""
        # 保存原始分析结果
        self.analysis_result = analysis

        # 更新表格视图
        if hasattr(self, 'analysis_table') and self.analysis_table:
            self.analysis_table.parse_analysis_to_table(analysis)
            # 确保表格视图是当前视图
            self.switch_to_table_view()

        # 更新文本视图
        if hasattr(self, 'analysis_text') and self.analysis_text:
            paragraphs = analysis.split('\n')
            styled_paragraphs = []
            for para in paragraphs:
                if para.strip():
                    styled_paragraphs.append(f'<p style="margin-bottom: 10px; color: #2c3e50;">{para}</p>')
            styled_analysis = ''.join(styled_paragraphs)

            # 整体样式设置
            styled_analysis = f'<div style="font-family: "Segoe UI", Arial, sans-serif; font-size: 16px; line-height: 1.6; padding: 10px;">{styled_analysis}</div>'
            self.analysis_text.setHtml(styled_analysis)

        self.status_bar.showMessage("营养分析完成")

        # 恢复按钮状态
        self.select_button.setEnabled(True)
        self.analyze_button.setEnabled(True)
        self.export_button.setEnabled(True)

        # 隐藏进度条
        self.progress_bar.hide()

    def on_error(self, error_msg):
        """错误处理"""
        self.status_bar.showMessage(f"错误: {error_msg}")
        QMessageBox.critical(self, "错误", error_msg)

        # 恢复按钮状态
        self.select_button.setEnabled(True)
        self.analyze_button.setEnabled(True)

        # 隐藏进度条
        self.progress_bar.hide()

    def switch_to_table_view(self):
        """切换到表格视图"""
        if hasattr(self, 'view_stack') and self.view_stack:
            self.view_stack.setCurrentIndex(0)  # 0是表格视图的索引
            self.table_view_button.setChecked(True)

    def switch_to_text_view(self):
        """切换到文本视图"""
        if hasattr(self, 'view_stack') and self.view_stack:
            self.view_stack.setCurrentIndex(1)  # 1是文本视图的索引
            self.text_view_button.setChecked(True)

    def export_report(self):
        """导出分析报告"""
        if not self.analysis_result:
            QMessageBox.warning(self, "警告", "没有可导出的分析结果")
            return

        file_dialog = QFileDialog()
        file_dialog.setAcceptMode(QFileDialog.AcceptSave)
        file_dialog.setNameFilter("文本文件 (*.txt);;HTML文件 (*.html);;CSV文件 (*.csv)")

        if file_dialog.exec():
            file_path = file_dialog.selectedFiles()[0]
            if file_path.endswith('.html'):
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.analysis_text.toHtml())
            elif file_path.endswith('.csv'):
                # 导出表格为CSV
                import csv
                with open(file_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    # 写入表头
                    headers = []
                    for col in range(self.analysis_table.columnCount()):
                        headers.append(self.analysis_table.horizontalHeaderItem(col).text())
                    writer.writerow(headers)

                    # 写入数据
                    for row in range(self.analysis_table.rowCount()):
                        row_data = []
                        for col in range(self.analysis_table.columnCount()):
                            item = self.analysis_table.item(row, col)
                            row_data.append(item.text() if item else "")
                        writer.writerow(row_data)
            else:
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(self.analysis_result)

            self.status_bar.showMessage(f"报告已导出到: {file_path}")

    def show_help(self):
        help_dialog = QDialog(self)
        help_dialog.setWindowTitle("使用帮助")
        help_dialog.setMinimumSize(600, 400)

        layout = QVBoxLayout(help_dialog)

        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setHtml("""
        <h2>番石榴食品配料营养安全分析工具使用指南</h2>

        <h3>功能介绍</h3>
        <p>本工具可以帮助您分析食品包装上的配料表和营养成分表，提供专业的营养分析和食品安全评估。</p>

        <h3>使用步骤</h3>
        <ol>
            <li>点击"选择图片"按钮，选择要分析的食品包装图片</li>
            <li>点击"分析营养成分"按钮，开始分析</li>
            <li>等待分析完成，查看分析结果</li>
            <li>可以点击"导出报告"按钮，将分析结果保存到本地</li>
        </ol>

        <h3>表格视图说明</h3>
        <p>表格视图提供精简的分析要点，按照以下顺序展示：</p>
        <ul>
            <li><b>总体评估</b>：对食品的整体评价</li>
            <li><b>营养要点</b>：关键营养成分信息</li>
            <li><b>成分安全</b>：过敏原、添加剂等安全信息</li>
            <li><b>优缺点</b>：食品的优缺点分析</li>
            <li><b>适用人群</b>：适合食用的人群建议</li>
        </ul>

        <h3>风险等级说明</h3>
        <ul>
            <li><b>高</b>：存在较高健康风险，需要特别注意</li>
            <li><b>中</b>：存在一定风险，需要适量控制</li>
            <li><b>低</b>：风险较低，可以正常食用</li>
        </ul>

        <h3>注意事项</h3>
        <ul>
            <li>请确保图片清晰，文字部分可读</li>
            <li>首次使用前，请先在"设置"中配置API密钥</li>
            <li>分析结果仅供参考，不能替代专业医疗建议</li>
        </ul>
        """)

        layout.addWidget(help_text)

        close_button = QPushButton("关闭")
        close_button.clicked.connect(help_dialog.accept)
        layout.addWidget(close_button)

        help_dialog.exec()

    def show_about(self):
        about_dialog = QDialog(self)
        about_dialog.setWindowTitle("关于")
        about_dialog.setMinimumSize(500, 300)

        layout = QVBoxLayout(about_dialog)

        # 添加应用图标
        icon_label = QLabel()
        icon_label.setPixmap(
            QPixmap(":/icons/app_icon.png").scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        icon_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(icon_label)

        # 添加应用名称和版本
        title_label = QLabel("番石榴食品配料营养安全分析工具")
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        version_label = QLabel("版本 1.0")
        version_label.setAlignment(Qt.AlignCenter)
        version_label.setStyleSheet("color: #7f8c8d;")
        layout.addWidget(version_label)

        # 添加描述
        desc_label = QLabel("一款专业的食品配料营养安全分析工具，帮助您了解食品的营养成分和安全性")
        desc_label.setAlignment(Qt.AlignCenter)
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)

        # 添加版权信息
        copyright_label = QLabel("© 2025 番石榴AI 版权所有")
        copyright_label.setAlignment(Qt.AlignCenter)
        copyright_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        layout.addWidget(copyright_label)

        # 添加关闭按钮
        close_button = QPushButton("关闭")
        close_button.clicked.connect(about_dialog.accept)
        layout.addWidget(close_button)

        about_dialog.exec()


if __name__ == "__main__":
    # 确保中文显示正常
    os.environ["QT_FONT_DPI"] = "96"

    app = QApplication(sys.argv)

    # 添加字体支持
    font_db = QFontDatabase()
    font_db.addApplicationFont(":/fonts/NotoSansSC-Regular.otf")

    window = FoodPackagingAnalysisTool()
    window.show()
    sys.exit(app.exec())