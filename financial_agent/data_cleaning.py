"""
数据清理模块 - 整合自 PythonProject6 + PPX-inspired PDF识别增强（v2）
功能: PDF提取（pymupdf rawdict字符级）、版面分析、XY-Cut阅读顺序、
      无边框表格提取、OCR自动混合、页眉页脚检测、表格清洗、财报数据处理
"""
import os
import re
import json
import io
import tempfile
from collections import Counter
from typing import Dict, Any, List, Optional, Tuple, Union
from datetime import datetime
from dataclasses import dataclass, field

import pandas as pd
import pdfplumber

from .config import ENABLE_OCR, OCR_LANG

# 尝试导入 pymupdf (PPX 核心引擎)
try:
    import pymupdf
    PYMUPDF_AVAILABLE = True
except (ImportError, Exception):
    PYMUPDF_AVAILABLE = False

# 尝试导入OCR，如果失败则不启用
try:
    from paddleocr import PaddleOCR
    OCR_AVAILABLE = True
except (ImportError, Exception):
    OCR_AVAILABLE = False

# 设置环境变量跳过PaddleOCR的模型源检查，减少启动时的网络请求
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


@dataclass
class CharSpan:
    """字符/Span 级信息（类似 PPX 的 KChar/KSpan）"""
    text: str
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    font_name: str = ""
    font_size: float = 0.0
    color: int = 0       # sRGB 编码
    bold: bool = False
    italic: bool = False
    origin: str = "pdf"  # "pdf" | "ocr"


@dataclass
class LayoutBlock:
    """版面块（类似 PPX 的 VObject + KBlock）"""
    bbox: Tuple[float, float, float, float]
    block_type: str       # "title" | "text" | "table" | "figure" | "header" | "footer" | "unknown"
    text: str = ""
    chars: List[CharSpan] = field(default_factory=list)
    page_num: int = 0
    confidence: float = 1.0
    font_size_avg: float = 0.0
    font_size_max: float = 0.0
    is_bold: bool = False

    @property
    def width(self): return self.bbox[2] - self.bbox[0]

    @property
    def height(self): return self.bbox[3] - self.bbox[1]

    @property
    def x0(self): return self.bbox[0]

    @property
    def y0(self): return self.bbox[1]

    @property
    def x1(self): return self.bbox[2]

    @property
    def y1(self): return self.bbox[3]

    @property
    def cx(self): return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self): return (self.bbox[1] + self.bbox[3]) / 2


@dataclass
class CleaningResult:
    """数据清理结果"""
    success: bool
    text: str = ""
    tables: List[pd.DataFrame] = None
    metadata: Dict[str, Any] = None
    error: str = ""
    blocks: List[LayoutBlock] = None
    images: List[Dict[str, Any]] = None

    def __post_init__(self):
        if self.tables is None:
            self.tables = []
        if self.metadata is None:
            self.metadata = {}
        if self.blocks is None:
            self.blocks = []
        if self.images is None:
            self.images = []


class DataCleaningModule:
    """数据清理模块 - 处理各种格式的财务数据

    PDF 提取能力（v2 增强版，对齐 PPX 核心策略）：
    1. 字符级提取 —— pymupdf rawdict → CharSpan（bbox/字体/颜色/粗斜体）
    2. 版面分析 —— 字号+位置+文本特征 → 标题/正文/表格/页眉/页脚
    3. 多栏阅读顺序 —— XY-Cut 递归分割 → 列优先后行序
    4. 表格提取 —— pymupdf find_tables（有线+无线）+ pdfplumber 补充
    5. OCR 自动混合 —— 扫描页/乱码页自动 OCR，与 PDF 字符去重合并
    """

    def __init__(self, enable_ocr: bool = ENABLE_OCR):
        self.enable_ocr = enable_ocr and OCR_AVAILABLE
        self._ocr_engine = None
        self._ocr_init_attempted = False

    def _get_ocr_engine(self):
        """懒加载 PaddleOCR"""
        if self._ocr_init_attempted:
            return self._ocr_engine
        self._ocr_init_attempted = True
        if not self.enable_ocr:
            return None
        try:
            self._ocr_engine = PaddleOCR(
                use_angle_cls=True, lang=OCR_LANG, show_log=False
            )
        except TypeError:
            self._ocr_engine = PaddleOCR(use_angle_cls=True, lang=OCR_LANG)
        except Exception:
            self.enable_ocr = False
            self._ocr_engine = None
        return self._ocr_engine

    # ==================== 文件读取入口 ====================

    def read_file(self, file_path: str, page_range: Optional[Union[Tuple[int, int], List[int]]] = None,
                  extract_images: bool = False) -> CleaningResult:
        """读取文件并清理数据"""
        if not os.path.exists(file_path):
            return CleaningResult(success=False, error=f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()

        try:
            if ext == '.pdf':
                return self.read_pdf(file_path, page_range=page_range, extract_images=extract_images)
            elif ext in ['.xlsx', '.xls']:
                return self.read_excel(file_path)
            elif ext == '.csv':
                return self.read_csv(file_path)
            elif ext == '.txt':
                return self.read_txt(file_path)
            elif ext in ['.png', '.jpg', '.jpeg']:
                return self.read_image(file_path)
            else:
                return CleaningResult(success=False, error=f"不支持的文件格式: {ext}")
        except Exception as e:
            return CleaningResult(success=False, error=str(e))

    # ==================== PDF 主入口 ====================

    def read_pdf(self, file_path: str,
                 page_range: Optional[Union[Tuple[int, int], List[int]]] = None,
                 extract_images: bool = False) -> CleaningResult:
        """读取PDF文件（v2 增强版：5 维对齐 PPX）

        流水线：
        1. pymupdf rawdict → CharSpan 字符级提取
        2. 启发式版面分析 → LayoutBlock 分类
        3. XY-Cut 阅读顺序 → 多栏正确排序
        4. pymupdf find_tables → 有线+无线表格
        5. OCR 自动混合 → 扫描页智能补全

        page_range: 页码范围，支持两种格式
          - Tuple[int, int]: (起始页, 结束页)，1-indexed，闭区间，如 (1, 10)
          - List[int]: 指定页码列表，1-indexed，如 [1, 3, 5, 7]
          - None: 处理全部页面
        extract_images: 是否提取 PDF 内嵌图片（图表/插图）
        """
        if not PYMUPDF_AVAILABLE:
            return self._read_pdf_plumber_only(file_path, page_range=page_range)

        try:
            doc = pymupdf.open(file_path)
            total_pages = len(doc)

            # 解析页码范围
            target_pages = self._resolve_page_range(page_range, total_pages)
            metadata = {"source": file_path, "format": "pdf",
                        "page_count": total_pages,
                        "extracted_pages": len(target_pages),
                        "page_range": f"{min(target_pages)}-{max(target_pages)}" if target_pages else "all"}
            metadata.update(self._extract_pdf_metadata(file_path))

            all_blocks: List[LayoutBlock] = []
            all_tables: List[pd.DataFrame] = []
            all_images: List[Dict[str, Any]] = []
            ocr_used_pages: List[int] = []

            for page_num in target_pages:
                page = doc[page_num - 1]  # 0-indexed
                page_rect = page.rect
                page_w, page_h = page_rect.width, page_rect.height

                # ---- 步骤 1: 字符级提取 ----
                chars = self._extract_chars(page, page_num)

                # ---- 步骤 2: 版面分析 ----
                blocks = self._classify_blocks(chars, page_w, page_h, page_num)

                # ---- 步骤 5: OCR 自动混合（扫描页/乱码检测） ----
                blocks, ocr_used = self._ocr_hybrid(page, blocks, page_num)
                if ocr_used:
                    ocr_used_pages.append(page_num)

                # ---- 步骤 3: XY-Cut 阅读顺序 ----
                blocks = self._apply_reading_order(blocks, page_w, page_h)

                # ---- 步骤 4: 表格提取 ----
                page_tables = self._extract_tables(page)
                for df in page_tables:
                    if not df.empty:
                        df.attrs['page_num'] = page_num
                        all_tables.append(df)

                # ---- 步骤 6: 图像提取（可选） ----
                if extract_images:
                    page_images = self._extract_page_images(page, page_num)
                    all_images.extend(page_images)

                all_blocks.extend(blocks)

            doc.close()

            # 全局页眉页脚过滤（跨页重复检测）
            all_blocks = self._filter_header_footer_blocks(all_blocks)

            # 拼接正文（过滤页眉页脚块）
            body_text = self._blocks_to_text([b for b in all_blocks
                if b.block_type not in ("header", "footer")])

            # 文本清洗
            cleaned_text = self.clean_text(body_text)
            cleaned_tables = [self.clean_table(df) for df in all_tables if not df.empty]

            metadata.update({
                "table_count": len(cleaned_tables),
                "block_count": len(all_blocks),
                "ocr_pages": ocr_used_pages,
                "extraction_method": "pymupdf_v2_char_level",
                "block_types": dict(Counter(b.block_type for b in all_blocks)),
                "layout_blocks": [
                    {"type": b.block_type, "bbox": b.bbox, "text_preview": b.text[:100],
                     "page": b.page_num, "font_avg": b.font_size_avg, "font_max": b.font_size_max}
                    for b in all_blocks
                ],
            })
            if all_images:
                metadata["image_count"] = len(all_images)
                metadata["image_pages"] = list(dict.fromkeys(img["page_num"] for img in all_images))

            return CleaningResult(
                success=True,
                text=cleaned_text,
                tables=cleaned_tables,
                blocks=all_blocks,
                images=all_images,
                metadata=metadata,
            )
        except Exception as e:
            import traceback
            print(f"  [WARN] pymupdf v2 解析失败 ({e})，回退到 pdfplumber")
            return self._read_pdf_plumber_only(file_path, page_range=page_range)

    def _read_pdf_plumber_only(self, file_path: str,
                               page_range: Optional[Union[Tuple[int, int], List[int]]] = None) -> CleaningResult:
        """pdfplumber 纯回退模式"""
        all_text = ""
        all_tables = []
        metadata = {"source": file_path, "format": "pdf", "extraction_method": "pdfplumber_fallback"}

        with pdfplumber.open(file_path) as pdf:
            total_pages = len(pdf.pages)
            metadata["page_count"] = total_pages
            target_pages = self._resolve_page_range(page_range, total_pages)

            for page_num in target_pages:
                page = pdf.pages[page_num - 1]
                try:
                    page_text = page.extract_text()
                    if page_text:
                        all_text += f"\n--- Page {page_num} ---\n{page_text}"
                except Exception:
                    pass
                try:
                    for table in page.extract_tables():
                        if table and len(table) > 0:
                            header = [str(c).strip() if c else "" for c in table[0]]
                            rows = [[str(c).strip() if c else "" for c in row] for row in table[1:]]
                            if rows:
                                df = pd.DataFrame(rows, columns=header) if len(header) == len(rows[0]) else pd.DataFrame(rows)
                                all_tables.append(df)
                except Exception:
                    pass

        return CleaningResult(
            success=True,
            text=self.clean_text(all_text),
            tables=[self.clean_table(df) for df in all_tables if not df.empty],
            metadata=metadata,
        )

    # ============== 步骤 1: 字符级提取（对齐 PPX rawdict） ==============

    def _extract_chars(self, page: "pymupdf.Page", page_num: int) -> List[CharSpan]:
        """使用 pymupdf get_text("dict") 提取字符级信息

        返回每个 span 的：文本、bbox、字体、字号、颜色、粗/斜体标记
        （PPX 等价：KChar + KSpan）
        """
        chars: List[CharSpan] = []
        try:
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") == 1:  # 图片块，跳过
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        if not text.strip():
                            continue
                        b = span["bbox"]
                        font_name = span.get("font", "")
                        font_size = span.get("size", 0)
                        color = span.get("color", 0)
                        flags = span.get("flags", 0)
                        bold = bool(flags & 2**3)     # bit 3 = bold
                        italic = bool(flags & 2**1)    # bit 1 = italic
                        chars.append(CharSpan(
                            text=text,
                            bbox=(b[0], b[1], b[2], b[3]),
                            font_name=font_name,
                            font_size=font_size,
                            color=color,
                            bold=bold,
                            italic=italic,
                            origin="pdf",
                        ))
        except Exception:
            pass
        return chars

    # ============== 步骤 2: 版面分析（启发式块分类） ==============

    def _classify_blocks(
        self, chars: List[CharSpan], page_w: float, page_h: float, page_num: int
    ) -> List[LayoutBlock]:
        """启发式版面分析：将字符按 Y 轴聚合为段落块，再分类

        分类规则（对齐 PPX 版面模型的输出类型）：
        - header: 页面顶部 12% 区域
        - footer: 页面底部 10% 区域
        - title:  字号 > 全局中位数 * 1.3 且文本较短
        - text:   普通正文
        - table:  留空（由 _extract_tables 填充），此处预标记
        """
        if not chars:
            return []

        # 按 Y 坐标聚合为行，再按行间距合并为块
        lines = self._group_chars_to_lines(chars)
        blocks = self._merge_lines_to_blocks(lines, page_w, page_num)

        all_font_sizes = [c.font_size for c in chars if c.font_size > 0]
        median_fs = sorted(all_font_sizes)[len(all_font_sizes) // 2] if all_font_sizes else 12

        classified: List[LayoutBlock] = []
        for blk in blocks:
            x0, y0, x1, y1 = blk.bbox
            text = blk.text

            # 计算字体统计
            fs_values = [c.font_size for c in blk.chars if c.font_size > 0]
            blk.font_size_avg = sum(fs_values) / len(fs_values) if fs_values else 0
            blk.font_size_max = max(fs_values) if fs_values else 0
            blk.is_bold = any(c.bold for c in blk.chars) if blk.chars else False

            # 位置判断
            in_header_zone = y0 < page_h * 0.12
            in_footer_zone = y1 > page_h * 0.90

            # 分类
            if in_header_zone and blk.font_size_avg <= median_fs * 1.1:
                blk.block_type = "header"
            elif in_footer_zone and blk.font_size_avg <= median_fs * 1.1:
                blk.block_type = "footer"
            elif blk.font_size_max >= median_fs * 1.3 and len(text) < 200:
                blk.block_type = "title"
            else:
                blk.block_type = "text"

            classified.append(blk)

        return classified

    def _group_chars_to_lines(self, chars: List[CharSpan]) -> List[List[CharSpan]]:
        """将 CharSpan 按 Y 坐标重叠分组为行"""
        if not chars:
            return []
        # 按 y0 排序
        sorted_chars = sorted(chars, key=lambda c: c.bbox[1])
        lines: List[List[CharSpan]] = []
        current_line: List[CharSpan] = [sorted_chars[0]]
        current_y0, current_y1 = sorted_chars[0].bbox[1], sorted_chars[0].bbox[3]

        for ch in sorted_chars[1:]:
            # 如果当前字符与当前行在 Y 方向有重叠，归为同一行
            if ch.bbox[1] <= current_y1 and ch.bbox[3] >= current_y0:
                current_line.append(ch)
                current_y0 = min(current_y0, ch.bbox[1])
                current_y1 = max(current_y1, ch.bbox[3])
            else:
                lines.append(current_line)
                current_line = [ch]
                current_y0, current_y1 = ch.bbox[1], ch.bbox[3]
        lines.append(current_line)

        # 每行内按 X 排序
        for line in lines:
            line.sort(key=lambda c: c.bbox[0])

        return lines

    def _merge_lines_to_blocks(
        self, lines: List[List[CharSpan]], page_w: float, page_num: int = 0,
        line_gap_ratio: float = 1.8
    ) -> List[LayoutBlock]:
        """将行按间距合并为段落块"""
        if not lines:
            return []

        # 计算行间距阈值
        line_heights = [max(c.bbox[3] - c.bbox[1] for c in line) for line in lines if line]
        avg_lh = sum(line_heights) / len(line_heights) if line_heights else 14
        gap_threshold = avg_lh * line_gap_ratio

        blocks: List[LayoutBlock] = []
        current_group: List[List[CharSpan]] = [lines[0]]

        for i in range(1, len(lines)):
            prev_y1 = max(c.bbox[3] for c in lines[i - 1])
            curr_y0 = min(c.bbox[1] for c in lines[i])
            if curr_y0 - prev_y1 < gap_threshold:
                current_group.append(lines[i])
            else:
                blocks.append(self._make_block(current_group, page_w, page_num))
                current_group = [lines[i]]
        blocks.append(self._make_block(current_group, page_w, page_num))

        return blocks

    def _make_block(
        self, line_group: List[List[CharSpan]], page_w: float, page_num: int = 0
    ) -> LayoutBlock:
        """从一组行创建一个 LayoutBlock"""
        all_chars = [c for line in line_group for c in line]
        x0 = min(c.bbox[0] for c in all_chars)
        y0 = min(c.bbox[1] for c in all_chars)
        x1 = max(c.bbox[2] for c in all_chars)
        y1 = max(c.bbox[3] for c in all_chars)

        # 按行内 X 顺序拼接文本
        text_lines = []
        for line in line_group:
            line_text = ""
            for ch in line:
                line_text += ch.text
            text_lines.append(line_text.strip())
        text = ' '.join(text_lines)

        return LayoutBlock(
            bbox=(x0, y0, x1, y1),
            block_type="text",
            text=text,
            chars=all_chars,
            page_num=page_num,
        )

    # ============== 步骤 3: XY-Cut 阅读顺序 ==============

    def _apply_reading_order(
        self, blocks: List[LayoutBlock], page_w: float, page_h: float
    ) -> List[LayoutBlock]:
        """XY-Cut 递归分割 → 多栏文档保持列优先阅读顺序

        算法（对齐 PPX _XYCut + _TowCut）：
        1. 先找最大水平间隙（X 轴）判断分栏
        2. 再找最大垂直间隙（Y 轴）判断分段
        3. 递归到每个子区域
        """
        if len(blocks) <= 1:
            return blocks

        return list(self._xycut(blocks, page_w))

    def _xycut(self, blocks: List[LayoutBlock], container_w: float) -> List[LayoutBlock]:
        """XY-Cut 递归核心"""
        if len(blocks) <= 1:
            return blocks

        # 先尝试 X 轴分割（分栏）
        x_gap, x_pos = self._find_max_gap(blocks, axis='x')
        if x_gap is not None and x_gap > container_w * 0.08:
            left = [b for b in blocks if b.x1 <= x_pos + 2]
            right = [b for b in blocks if b.x0 >= x_pos - 2]
            middle = [b for b in blocks if b not in left and b not in right]
            if left and right:
                # 列优先：先处理左列全部，再处理右列全部
                result = self._xycut(left, container_w)
                result.extend(self._xycut(right, container_w))
                result.extend(self._xycut(middle, container_w))
                return result

        # 再尝试 Y 轴分割（分段）
        y_gap, y_pos = self._find_max_gap(blocks, axis='y')
        if y_gap is not None and y_gap > 15:
            above = [b for b in blocks if b.y0 >= y_pos - 2]
            below = [b for b in blocks if b.y1 <= y_pos + 2]
            middle = [b for b in blocks if b not in above and b not in below]
            if above and below:
                result = self._xycut(above, container_w)
                result.extend(self._xycut(middle, container_w))
                result.extend(self._xycut(below, container_w))
                return result

        # 无法再分，按 Y 降序排列（上→下）
        return sorted(blocks, key=lambda b: (b.y0, b.x0))

    def _find_max_gap(
        self, blocks: List[LayoutBlock], axis: str
    ) -> Tuple[Optional[float], Optional[float]]:
        """找到块之间最大的间隙位置"""
        if axis == 'x':
            # 按 x0 排序
            sorted_blocks = sorted(blocks, key=lambda b: b.x0)
            max_gap = 0
            gap_pos = None
            max_end = sorted_blocks[0].x1
            for b in sorted_blocks[1:]:
                if b.x0 > max_end:
                    gap = b.x0 - max_end
                    if gap > max_gap:
                        max_gap = gap
                        gap_pos = (b.x0 + max_end) / 2
                max_end = max(max_end, b.x1)
            return (max_gap, gap_pos) if max_gap > 0 else (None, None)
        else:
            # 按 y1 降序排列（从页面顶部到底部）
            sorted_blocks = sorted(blocks, key=lambda b: b.y1, reverse=True)
            max_gap = 0
            gap_pos = None
            min_start = sorted_blocks[0].y0
            for b in sorted_blocks[1:]:
                if min_start - b.y1 > 0:
                    gap = min_start - b.y1
                    if gap > max_gap:
                        max_gap = gap
                        gap_pos = (b.y1 + min_start) / 2
                min_start = min(min_start, b.y0)
            return (max_gap, gap_pos) if max_gap > 0 else (None, None)

    # ============== 步骤 4: 表格提取 ==============

    def _extract_tables(self, page: "pymupdf.Page") -> List[pd.DataFrame]:
        """多策略表格提取

        策略 1: pymupdf find_tables() — 支持有边框和无边框表格
        策略 2: pdfplumber — 仅限有线条表格（作为补充）
        """
        tables: List[pd.DataFrame] = []

        # 策略 1: pymupdf（主力）
        try:
            found = page.find_tables()
            for t in found:
                try:
                    data = t.extract()
                    if data and len(data) > 0:
                        header = [str(c).strip() if c else "" for c in data[0]]
                        rows = [[str(c).strip() if c else "" for c in row] for row in data[1:]]
                        if rows:
                            df = pd.DataFrame(rows, columns=header) if len(header) == len(rows[0]) else pd.DataFrame(rows)
                            tables.append(df)
                except Exception:
                    continue
        except Exception:
            pass

        # 策略 2: pdfplumber 补充（提取 pymupdf 漏掉的有线表格）
        try:
            # 将当前页导出为单页临时 PDF，供 pdfplumber 提取表格
            tmp_pdf_path = None
            try:
                tmp_fd, tmp_pdf_path = tempfile.mkstemp(suffix='.pdf')
                os.close(tmp_fd)
                single_page_doc = pymupdf.open()
                single_page_doc.insert_pdf(page.parent, from_page=page.number, to_page=page.number)
                single_page_doc.save(tmp_pdf_path)
                single_page_doc.close()

                with pdfplumber.open(tmp_pdf_path) as plumber_pdf:
                    for plumber_page in plumber_pdf.pages:
                        plumber_tables = plumber_page.extract_tables()
                        if plumber_tables:
                            for pt in plumber_tables:
                                if pt and len(pt) > 0:
                                    header = [str(c).strip() if c else "" for c in pt[0]]
                                    rows = [[str(c).strip() if c else "" for c in row] for row in pt[1:]]
                                    if rows:
                                        # 检查是否与 pymupdf 已提取的表格重复
                                        is_duplicate = False
                                        new_header_str = " ".join(header)
                                        for existing_df in tables:
                                            existing_header_str = " ".join(str(c) for c in existing_df.columns)
                                            header_similarity = len(set(new_header_str) & set(existing_header_str)) / max(len(new_header_str), len(existing_header_str), 1)
                                            if header_similarity > 0.8 and len(rows) == len(existing_df):
                                                is_duplicate = True
                                                break
                                        if not is_duplicate:
                                            df = pd.DataFrame(rows, columns=header) if len(header) == len(rows[0]) else pd.DataFrame(rows)
                                            tables.append(df)
            finally:
                if tmp_pdf_path and os.path.exists(tmp_pdf_path):
                    os.unlink(tmp_pdf_path)
        except Exception:
            pass

        return tables

    # ============== 步骤 5: OCR 自动混合 ==============

    def _ocr_hybrid(
        self, page: "pymupdf.Page", blocks: List[LayoutBlock], page_num: int
    ) -> Tuple[List[LayoutBlock], bool]:
        """OCR 自动混合：检测文本质量，对缺字/乱码/空页自动 OCR

        判断条件（对齐 PPX OCRMode.AUTO）：
        - 页面文本覆盖率 < 5%（即几乎无嵌入文本 → 扫描件）
        - 文本中 CJK 字符占比 < 10%（乱码或全英文，但 PDF 声称有中文）
        - 总字数 < 50（内容过少）
        """
        if not self.enable_ocr:
            return blocks, False

        all_text = "".join(b.text for b in blocks if b.block_type not in ("header", "footer"))
        total_chars = len(all_text)
        cjk_chars = len(re.findall(r'[一-鿿㐀-䶿]', all_text))
        cjk_ratio = cjk_chars / max(total_chars, 1)

        # 检测是否为扫描件/缺字页
        page_area = page.rect.width * page.rect.height
        text_bbox_area = 0
        for b in blocks:
            text_bbox_area += (b.x1 - b.x0) * (b.y1 - b.y0)
        coverage = text_bbox_area / max(page_area, 1)

        needs_ocr = (
            coverage < 0.05 or
            total_chars < 50 or
            (total_chars > 100 and cjk_ratio < 0.10)
        )

        if not needs_ocr:
            return blocks, False

        ocr = self._get_ocr_engine()
        if not ocr:
            return blocks, False

        try:
            # 将页面渲染为图片，跑 OCR
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            img = io.BytesIO(img_bytes)

            result = ocr.ocr(img, cls=True)
            ocr_chars: List[CharSpan] = []

            for line_group in result:
                if not line_group:
                    continue
                for word in line_group:
                    bbox_points = word[0]
                    text = word[1][0]
                    confidence = word[1][1]
                    x0 = min(p[0] for p in bbox_points)
                    y0 = min(p[1] for p in bbox_points)
                    x1 = max(p[0] for p in bbox_points)
                    y1 = max(p[1] for p in bbox_points)

                    ocr_chars.append(CharSpan(
                        text=text,
                        bbox=(x0, y0, x1, y1),
                        origin="ocr",
                        font_size=(y1 - y0),
                    ))

            if ocr_chars:
                # 去除与已有 PDF 字符重叠的 OCR 结果（对齐 PPX 去重策略）
                pdf_chars = [c for b in blocks for c in b.chars if c.origin == "pdf"]
                ocr_chars = self._dedupe_ocr_chars(ocr_chars, pdf_chars)

                # 为 OCR 字符创建新的块
                page_w, page_h = page.rect.width, page.rect.height
                ocr_blocks = self._classify_blocks(ocr_chars, page_w, page_h, page_num)

                # 替换原有块（OCR 结果更完整）
                if len(ocr_chars) > len(pdf_chars) * 1.5:
                    blocks = ocr_blocks

                return blocks, True
        except Exception:
            pass

        return blocks, False

    def _dedupe_ocr_chars(
        self, ocr_chars: List[CharSpan], pdf_chars: List[CharSpan], overlap_threshold: float = 0.5
    ) -> List[CharSpan]:
        """去除 OCR 结果中与 PDF 字符重叠的字符（对齐 PPX 去重逻辑）"""
        if not pdf_chars:
            return ocr_chars

        def overlap_ratio(a: CharSpan, b: CharSpan) -> float:
            """计算两个 bbox 的交集占较小者的比例"""
            ix0 = max(a.bbox[0], b.bbox[0])
            iy0 = max(a.bbox[1], b.bbox[1])
            ix1 = min(a.bbox[2], b.bbox[2])
            iy1 = min(a.bbox[3], b.bbox[3])
            if ix1 <= ix0 or iy1 <= iy0:
                return 0.0
            inter_area = (ix1 - ix0) * (iy1 - iy0)
            a_area = (a.bbox[2] - a.bbox[0]) * (a.bbox[3] - a.bbox[1])
            b_area = (b.bbox[2] - b.bbox[0]) * (b.bbox[3] - b.bbox[1])
            smaller = min(a_area, b_area)
            return inter_area / smaller if smaller > 0 else 0.0

        kept: List[CharSpan] = []
        for oc in ocr_chars:
            max_ol = max((overlap_ratio(oc, pc) for pc in pdf_chars), default=0.0)
            if max_ol < overlap_threshold:
                kept.append(oc)
        return kept

    # ============== 页眉页脚过滤（块级别） ==============

    def _filter_header_footer_blocks(self, all_blocks: List[LayoutBlock]) -> List[LayoutBlock]:
        """全局页眉页脚过滤：跨页重复的 header/footer 块标记后保留识别但降低置信度"""
        if len(all_blocks) < 3:
            return all_blocks

        # 收集所有 header/footer 块的文本
        hf_blocks = [b for b in all_blocks if b.block_type in ("header", "footer")]
        text_counter = Counter(b.text.strip() for b in hf_blocks if b.text.strip())

        # 超过 60% 页面出现 → 确认标记
        threshold = max(2, len(set(b.page_num for b in all_blocks)) * 0.6)
        for b in hf_blocks:
            if text_counter.get(b.text.strip(), 0) >= threshold:
                b.confidence = 0.1  # 低置信度 = 过滤信号

        return all_blocks

    def _blocks_to_text(self, blocks: List[LayoutBlock]) -> str:
        """将 LayoutBlock 列表转换为文本（按阅读顺序）"""
        # 按页面分组，再按 Y 排序
        pages: Dict[int, List[LayoutBlock]] = {}
        for b in blocks:
            pages.setdefault(b.page_num, []).append(b)

        result_parts = []
        for page_num in sorted(pages.keys()):
            page_blocks = sorted(pages[page_num], key=lambda b: (b.y0, b.x0))
            page_text = ""
            for b in page_blocks:
                if b.confidence < 0.5:
                    continue  # 过滤低置信度块
                if b.block_type == "title":
                    page_text += f"\n## {b.text}\n"
                else:
                    page_text += b.text + "\n"
            if page_text.strip():
                result_parts.append(f"--- Page {page_num} ---\n{page_text.strip()}")

        return "\n".join(result_parts)

    # ==================== 结构化读取 ====================

    def read_pdf_structured(self, file_path: str,
                            page_range: Optional[Union[Tuple[int, int], List[int]]] = None,
                            extract_images: bool = False) -> CleaningResult:
        """读取PDF并输出结构化结果（专为年报/研报优化）

        额外提供：
        - layout_blocks: 每页的块级内容（类型/bbox/文本/字体信息）
        - sections: 财报章节自动分割
        - header_samples / footer_samples
        """
        # 先走 v2 增强流程
        result = self.read_pdf(file_path, page_range=page_range, extract_images=extract_images)

        if not result.success:
            return result

        # 章节分割
        sections = self._split_into_sections(result.text)

        # 提取元数据增强
        metadata = dict(result.metadata)
        metadata.update({
            "section_count": len(sections),
            "sections": sections,
            "header_samples": list(dict.fromkeys(
                b.text.strip() for b in result.blocks
                if b.block_type == "header" and b.text.strip()
            ))[:5],
            "footer_samples": list(dict.fromkeys(
                b.text.strip() for b in result.blocks
                if b.block_type == "footer" and b.text.strip()
            ))[:5],
        })

        return CleaningResult(
            success=True,
            text=result.text,
            tables=result.tables,
            blocks=result.blocks,
            metadata=metadata,
        )

    # ==================== 非 PDF 文件读取 ====================

    def read_excel(self, file_path: str) -> CleaningResult:
        """读取Excel文件"""
        try:
            xl_file = pd.ExcelFile(file_path)
            all_tables = []
            for sheet_name in xl_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                cleaned_df = self.clean_table(df)
                if not cleaned_df.empty:
                    cleaned_df.attrs['sheet_name'] = sheet_name
                    all_tables.append(cleaned_df)
            return CleaningResult(
                success=True, tables=all_tables,
                metadata={"source": file_path, "format": "excel",
                          "sheet_count": len(xl_file.sheet_names),
                          "sheet_names": xl_file.sheet_names}
            )
        except Exception as e:
            return CleaningResult(success=False, error=str(e))

    def read_csv(self, file_path: str) -> CleaningResult:
        """读取CSV文件"""
        try:
            encodings = ['utf-8', 'gbk', 'gb2312', 'utf-8-sig']
            df = None
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                return CleaningResult(success=False, error="无法解码CSV文件")
            cleaned_df = self.clean_table(df)
            return CleaningResult(
                success=True, tables=[cleaned_df],
                metadata={"source": file_path, "format": "csv", "row_count": len(cleaned_df)}
            )
        except Exception as e:
            return CleaningResult(success=False, error=str(e))

    def read_txt(self, file_path: str) -> CleaningResult:
        """读取文本文件"""
        try:
            encodings = ['utf-8', 'gbk', 'gb2312']
            content = None
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            if content is None:
                return CleaningResult(success=False, error="无法解码文本文件")
            return CleaningResult(
                success=True, text=self.clean_text(content),
                metadata={"source": file_path, "format": "txt", "char_count": len(self.clean_text(content))}
            )
        except Exception as e:
            return CleaningResult(success=False, error=str(e))

    def read_image(self, file_path: str) -> CleaningResult:
        """读取图片文件（OCR识别）"""
        ocr = self._get_ocr_engine()
        if not self.enable_ocr or not ocr:
            return CleaningResult(success=False, error="OCR未启用或未安装paddleocr")
        try:
            result = ocr.ocr(file_path, cls=True)
            texts = []
            for line in result:
                if line:
                    for word in line:
                        texts.append(word[1][0])
            full_text = " ".join(texts)
            return CleaningResult(
                success=True, text=self.clean_text(full_text),
                metadata={"source": file_path, "format": "image", "ocr_enabled": True}
            )
        except Exception as e:
            return CleaningResult(success=False, error=str(e))

    # ==================== 数据清洗 ====================

    def clean_text(self, raw_text: str) -> str:
        """清洗文本数据"""
        if not raw_text:
            return ""
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1F\x7F]', '', raw_text)
        cleaned = re.sub(r'[ \t]+', ' ', cleaned)
        cleaned = re.sub(r'\n[ \t]*\n[ \t]*\n+', '\n\n', cleaned)
        cleaned = re.sub(r'([^一-鿿])[ \t]{2,}([^一-鿿])', r'\1 \2', cleaned)
        return cleaned.strip()

    def clean_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗表格数据"""
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        df = df.dropna(how='all', axis=0)
        df = df.dropna(how='all', axis=1)
        if df.empty:
            return df
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ['_'.join(str(c) for c in col if c).strip() for col in df.columns.values]
        df.columns = [str(col).strip() for col in df.columns]
        for col in df.columns:
            try:
                series = df[col]
                if pd.api.types.is_numeric_dtype(series):
                    df[col] = pd.to_numeric(series, errors='coerce')
                else:
                    series = series.astype(str).str.strip()
                    series = series.str.replace('\n', ' ', regex=False)
                    series = series.replace(['nan', 'None', 'null', ''], pd.NA)
                    df[col] = series
            except Exception:
                continue
        return df.reset_index(drop=True)

    # ==================== PDF 辅助方法 ====================

    def _extract_pdf_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取 PDF 元数据"""
        meta = {}
        if PYMUPDF_AVAILABLE:
            try:
                doc = pymupdf.open(file_path)
                info = doc.metadata
                field_map = {
                    "title": "pdf_title", "author": "pdf_author",
                    "subject": "pdf_subject", "creator": "pdf_creator",
                    "producer": "pdf_producer",
                    "creationDate": "pdf_creation_date", "modDate": "pdf_mod_date",
                }
                for src, dst in field_map.items():
                    val = info.get(src, "")
                    if val and val.strip():
                        meta[dst] = re.sub(r'^D:', '', val.strip())
                doc.close()
            except Exception:
                pass
        return meta

    def _resolve_page_range(
        self, page_range: Optional[Union[Tuple[int, int], List[int]]], total_pages: int
    ) -> List[int]:
        """解析页码范围，返回 1-indexed 页码列表"""
        if page_range is None:
            return list(range(1, total_pages + 1))

        if isinstance(page_range, tuple) and len(page_range) == 2:
            start, end = page_range
            start = max(1, start)
            end = min(total_pages, end)
            return list(range(start, end + 1))

        if isinstance(page_range, list):
            return sorted(p for p in page_range if 1 <= p <= total_pages)

        return list(range(1, total_pages + 1))

    def _extract_page_images(self, page: "pymupdf.Page", page_num: int) -> List[Dict[str, Any]]:
        """提取 PDF 页面中嵌入的图片/图表

        返回每张图片的元数据：页码、位置、尺寸、临时文件路径
        """
        images: List[Dict[str, Any]] = []
        try:
            img_list = page.get_images(full=True)
            for img_idx, img_info in enumerate(img_list):
                try:
                    xref = img_info[0]
                    base_image = page.parent.extract_image(xref)
                    img_bytes = base_image.get("image")
                    img_ext = base_image.get("ext", "png")
                    img_w = base_image.get("width", 0)
                    img_h = base_image.get("height", 0)

                    if not img_bytes:
                        continue

                    # 过滤过小的图片（可能是图标/装饰元素）
                    if img_w < 100 or img_h < 100:
                        continue

                    # 查找该图片在页面上的位置
                    img_bbox = None
                    for block in page.get_image_bbox(img_info):
                        img_bbox = block
                        break

                    # 保存到临时文件
                    tmp_path = tempfile.mktemp(suffix=f".{img_ext}")
                    with open(tmp_path, 'wb') as f:
                        f.write(img_bytes)

                    images.append({
                        "page_num": page_num,
                        "index": img_idx,
                        "width": img_w,
                        "height": img_h,
                        "ext": img_ext,
                        "bbox": img_bbox,
                        "tmp_path": tmp_path,
                    })
                except Exception:
                    continue
        except Exception:
            pass
        return images

    @staticmethod
    def save_extracted_images(images: List[Dict[str, Any]], output_dir: str) -> List[str]:
        """将提取的图片保存到指定目录，返回永久路径列表"""
        os.makedirs(output_dir, exist_ok=True)
        saved_paths = []
        for img in images:
            src = img.get("tmp_path", "")
            if src and os.path.exists(src):
                dst = os.path.join(output_dir,
                    f"page{img['page_num']}_img{img['index']}.{img['ext']}")
                try:
                    os.rename(src, dst)
                    img["saved_path"] = dst
                    saved_paths.append(dst)
                except Exception:
                    # cross-device rename fails, try copy
                    import shutil
                    shutil.copy2(src, dst)
                    img["saved_path"] = dst
                    saved_paths.append(dst)
        return saved_paths

    def _split_into_sections(self, text: str) -> List[Dict[str, Any]]:
        """将年报/研报正文按章节标题分割"""
        section_patterns = [
            r'^[一二三四五六七八九十]+[、．.）\)]\s*.{2,}',
            r'^\d+(?:\.\d+)*\s+[^\d\s].{2,}',
            r'^第[一二三四五六七八九十\d]+节[：:\s]*.{0,30}',
            r'^第[一二三四五六七八九十\d]+章[：:\s]*.{0,30}',
        ]
        keyword_sections = [
            "重要提示", "目录", "释义", "公司简介", "公司基本情况",
            "管理层讨论与分析", "管理层讨论", "经营情况讨论与分析",
            "公司治理", "董事会报告", "监事会报告",
            "财务报告", "审计报告", "独立审计", "内部控制",
            "合并财务报表", "合并资产负债表", "合并利润表", "合并现金流量表",
            "母公司财务报表", "财务报表附注", "财务报表注释",
            "主要财务指标", "财务指标", "会计数据和财务指标摘要",
            "股本变动及股东情况", "股东情况",
            "董事、监事、高级管理人员", "员工情况",
            "优先股相关情况", "债券相关情况",
            "风险", "风险管理", "风险因素",
            "投资", "募集资金", "重大合同",
            "关联交易", "对外担保",
            "备查文件", "释义及备查文件",
        ]
        lines = text.split('\n')
        sections = []
        current_section = {"title": "报告开篇", "start_line": 0, "char_count": 0}
        current_text = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                current_text.append("")
                continue
            is_header = any(re.match(p, stripped) for p in section_patterns)
            if not is_header:
                is_header = any(kw in stripped and len(stripped) < 80 for kw in keyword_sections)
            if is_header and len(stripped) < 100:
                current_section["text"] = '\n'.join(current_text).strip()
                current_section["char_count"] = len(current_section["text"])
                sections.append(current_section)
                current_section = {"title": stripped, "start_line": i, "char_count": 0}
                current_text = []
            else:
                current_text.append(stripped)
        current_section["text"] = '\n'.join(current_text).strip()
        current_section["char_count"] = len(current_section["text"])
        sections.append(current_section)
        filtered = []
        for sec in sections:
            if sec["char_count"] < 50 and filtered:
                filtered[-1]["char_count"] += sec["char_count"]
                filtered[-1]["text"] += "\n" + sec["title"] + "\n" + sec["text"]
            else:
                filtered.append(sec)
        return filtered

    def extract_financial_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """从表格中提取财务数据"""
        result = {"numeric_columns": [], "text_columns": [], "date_columns": [], "summary": {}}
        for col in df.columns:
            series = df[col]
            if 'date' in col.lower() or '时间' in col or '日期' in col:
                result["date_columns"].append(col)
                continue
            if pd.api.types.is_numeric_dtype(series):
                result["numeric_columns"].append(col)
                result["summary"][col] = {
                    "mean": float(series.mean()) if not series.empty else 0,
                    "sum": float(series.sum()) if not series.empty else 0,
                    "count": int(series.count())
                }
            else:
                numeric_series = pd.to_numeric(series, errors='coerce')
                if numeric_series.notna().sum() / len(series) > 0.5:
                    result["numeric_columns"].append(col)
                else:
                    result["text_columns"].append(col)
        return result

    # 财务表格类型特征库
    FINANCIAL_TABLE_PATTERNS = {
        "balance_sheet": {
            "type_cn": "资产负债表",
            "keywords": ["资产总计", "负债合计", "所有者权益", "流动资产", "非流动资产",
                        "流动负债", "非流动负债", "应收票据", "应付票据", "货币资金",
                        "短期借款", "长期借款", "实收资本", "资本公积", "未分配利润"],
            "min_keyword_match": 3,
        },
        "income_statement": {
            "type_cn": "利润表/损益表",
            "keywords": ["营业收入", "营业成本", "营业利润", "利润总额", "净利润",
                        "归属于母公司", "归属于上市公司股东", "基本每股收益", "稀释每股收益",
                        "销售费用", "管理费用", "财务费用", "研发费用", "投资收益",
                        "其他收益", "营业外收入", "营业外支出", "所得税费用"],
            "min_keyword_match": 2,
        },
        "cash_flow_statement": {
            "type_cn": "现金流量表",
            "keywords": ["经营活动产生的现金流量", "投资活动产生的现金流量",
                        "筹资活动产生的现金流量", "现金及现金等价物", "销售商品",
                        "购买商品", "支付给职工", "购建固定资产", "吸收投资",
                        "取得借款", "偿还债务", "分配股利"],
            "min_keyword_match": 2,
        },
        "key_financial_indicators": {
            "type_cn": "主要财务指标",
            "keywords": ["每股收益", "每股净资产", "净资产收益率", "ROE", "ROA",
                        "毛利率", "净利率", "资产负债率", "流动比率", "速动比率",
                        "应收账款周转", "存货周转", "总资产周转", "同比增长", "环比增长"],
            "min_keyword_match": 2,
        },
        "revenue_breakdown": {
            "type_cn": "营收构成/分业务",
            "keywords": ["主营业务收入", "分产品", "分行业", "分地区", "营收构成",
                        "收入构成", "主营业务成本", "毛利率", "占营业收入比重"],
            "min_keyword_match": 2,
        },
        "shareholder_structure": {
            "type_cn": "股东结构/股本",
            "keywords": ["前十大股东", "股东名称", "持股数量", "持股比例",
                        "无限售", "有限售", "股份性质", "股本结构", "总股本"],
            "min_keyword_match": 2,
        },
    }

    def classify_financial_table(self, df: pd.DataFrame) -> str:
        """自动识别财务表格类型

        返回表格类型标识: balance_sheet / income_statement / cash_flow_statement /
        key_financial_indicators / revenue_breakdown / shareholder_structure / unknown
        """
        if df is None or df.empty:
            return "unknown"

        # 收集所有表头和数据文本
        all_text = " ".join(str(c) for c in df.columns)
        for row_idx in range(min(10, len(df))):
            row_text = " ".join(str(v) for v in df.iloc[row_idx].values if pd.notna(v))
            all_text += " " + row_text

        best_type = "unknown"
        best_score = 0

        for table_type, patterns in self.FINANCIAL_TABLE_PATTERNS.items():
            match_count = 0
            for kw in patterns["keywords"]:
                if kw in all_text:
                    match_count += 1
            if match_count >= patterns["min_keyword_match"]:
                # 计算得分（匹配数 / 最少需要数）
                score = match_count / patterns["min_keyword_match"]
                if score > best_score:
                    best_score = score
                    best_type = table_type

        return best_type

    def classify_all_tables(self, tables: List[pd.DataFrame]) -> Dict[str, List[int]]:
        """对所有表格分类，返回 {类型: [表格索引列表]}"""
        classified: Dict[str, List[int]] = {}
        for i, df in enumerate(tables):
            t = self.classify_financial_table(df)
            classified.setdefault(t, []).append(i)
        return classified

    def save_cleaned_data(
        self, result: CleaningResult, output_dir: str = None, prefix: str = "cleaned"
    ) -> Dict[str, str]:
        """保存清理后的数据"""
        if output_dir is None:
            output_dir = os.path.join(os.path.expanduser("~"), "Desktop", "金融数据清理结果")
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_files = {}
        if result.text:
            text_file = os.path.join(output_dir, f"{prefix}_text_{timestamp}.txt")
            with open(text_file, 'w', encoding='utf-8') as f:
                f.write(result.text)
            saved_files['text'] = text_file
        if result.tables:
            if len(result.tables) == 1:
                excel_file = os.path.join(output_dir, f"{prefix}_data_{timestamp}.xlsx")
                result.tables[0].to_excel(excel_file, index=False)
                saved_files['excel'] = excel_file
            else:
                excel_file = os.path.join(output_dir, f"{prefix}_data_{timestamp}.xlsx")
                with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
                    for i, df in enumerate(result.tables):
                        sheet_name = df.attrs.get('sheet_name', f'Sheet{i+1}')
                        df.to_excel(writer, sheet_name=sheet_name[:31], index=False)
                saved_files['excel'] = excel_file
        return saved_files
