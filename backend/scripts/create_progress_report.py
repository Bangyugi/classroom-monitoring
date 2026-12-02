# -*- coding: utf-8 -*-
"""
Script to generate the updated Progress Report for Graduation Thesis:
"Research and Development of an AIoT System for Detecting Mobile Phone Use in Examination Rooms"
Student: Nguyen Van Thanh (ID: 2022602644)
Advisor: Phan Thi Thu Hang
Hanoi University of Industry (HaUI) - School of Electronics and Electrical Engineering

Scenario:
- Completed: Section 3.1 (Theory, Data, Repartition) and Section 3.2 (AI Cascade Engine: Level 0, 1, 2).
- Preparing to start: Section 3.3 (FastAPI Backend, Database, Real-time WebSocket/Streamer).
- Upcoming: Frontend Dashboard, Full System Evaluation, Thesis Writing.
- Overall Progress: ~45% - 50% (On schedule for Mid-term Milestone).
"""

import os
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

def set_cell_background(cell, fill_hex):
    """Set background color of a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=120, bottom=120, left=160, right=160):
    """Set cell padding in dxa (1 pt = 20 dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)

def add_header_footer(doc):
    """Add professional running header and footer."""
    section = doc.sections[0]
    
    # Header
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run("Trường Đại học Công nghiệp Hà Nội – Trường Điện - Điện tử | Báo cáo tiến độ ĐATN")
    hrun.font.name = "Times New Roman"
    hrun.font.size = Pt(8.5)
    hrun.font.italic = True
    hrun.font.color.rgb = RGBColor(120, 120, 120)

    # Footer
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    frun1 = fp.add_run("SVTH: Nguyễn Văn Thành – MSV: 2022602644 | Đề tài: AIoT Giám sát phòng thi")
    frun1.font.name = "Times New Roman"
    frun1.font.size = Pt(8.5)
    frun1.font.italic = True
    frun1.font.color.rgb = RGBColor(120, 120, 120)

def style_heading1(p):
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(13.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(27, 54, 93) # Deep Navy

def style_heading2(p):
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.name = "Times New Roman"
        r.font.size = Pt(12.5)
        r.font.bold = True
        r.font.color.rgb = RGBColor(40, 78, 120) # Slate Navy

def add_body_p(doc, text="", bold_prefix="", italic_note=""):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.3)
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(12)
        r_pre.font.bold = True
        r_pre.font.color.rgb = RGBColor(30, 30, 30)
    
    if text:
        r_txt = p.add_run(text)
        r_txt.font.name = "Times New Roman"
        r_txt.font.size = Pt(12)
        r_txt.font.color.rgb = RGBColor(40, 40, 40)
        
    if italic_note:
        r_it = p.add_run(italic_note)
        r_it.font.name = "Times New Roman"
        r_it.font.size = Pt(12)
        r_it.font.italic = True
        r_it.font.color.rgb = RGBColor(80, 80, 80)
        
    return p

def add_bullet_p(doc, text, bold_prefix=""):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.font.name = "Times New Roman"
        r_pre.font.size = Pt(12)
        r_pre.font.bold = True
        r_pre.font.color.rgb = RGBColor(30, 30, 30)
        
    r_txt = p.add_run(text)
    r_txt.font.name = "Times New Roman"
    r_txt.font.size = Pt(12)
    r_txt.font.color.rgb = RGBColor(40, 40, 40)
    return p

def create_table_styled(doc, rows, cols, col_widths, col_headers):
    """Create a beautifully styled table."""
    table = doc.add_table(rows=rows, cols=cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    
    # Style Header Row
    hdr_cells = table.rows[0].cells
    for i, title in enumerate(col_headers):
        hdr_cells[i].text = title
        set_cell_background(hdr_cells[i], "1F4E79") # Deep navy blue
        set_cell_margins(hdr_cells[i], top=140, bottom=140, left=140, right=140)
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.font.bold = True
            r.font.color.rgb = RGBColor(255, 255, 255)
            
    # Set widths for all cells
    for row in table.rows:
        for idx, width in enumerate(col_widths):
            row.cells[idx].width = width
            
    return table

def style_data_row(row, bg_color=None, align_list=None):
    for idx, cell in enumerate(row.cells):
        if bg_color:
            set_cell_background(cell, bg_color)
        set_cell_margins(cell, top=100, bottom=100, left=120, right=120)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        if align_list and idx < len(align_list):
            p.alignment = align_list[idx]
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
            r.font.color.rgb = RGBColor(40, 40, 40)

def build_progress_report(output_path):
    doc = docx.Document()
    
    # Page Margins & Size (A4: 210 x 297 mm)
    section = doc.sections[0]
    section.page_width = Inches(8.27)   # 21.0 cm
    section.page_height = Inches(11.69) # 29.7 cm
    section.top_margin = Inches(0.79)   # 2.0 cm
    section.bottom_margin = Inches(0.79)# 2.0 cm
    section.left_margin = Inches(1.18)  # 3.0 cm (chuẩn đóng gáy)
    section.right_margin = Inches(0.79) # 2.0 cm
    
    add_header_footer(doc)
    
    # ==========================
    # HEADER: QUỐC HIỆU & TÊN TRƯỜNG
    # ==========================
    header_table = doc.add_table(rows=1, cols=2)
    header_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header_table.autofit = False
    
    cell_left = header_table.cell(0, 0)
    cell_right = header_table.cell(0, 1)
    cell_left.width = Inches(3.1)
    cell_right.width = Inches(3.2)
    
    # Left Header: University Info
    p_left = cell_left.paragraphs[0]
    p_left.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_left.paragraph_format.space_before = Pt(0)
    p_left.paragraph_format.space_after = Pt(2)
    p_left.paragraph_format.line_spacing = 1.1
    
    r1 = p_left.add_run("BỘ CÔNG THƯƠNG\n")
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(10.5)
    
    r2 = p_left.add_run("TRƯỜNG ĐẠI HỌC CÔNG NGHIỆP HÀ NỘI\n")
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(10.5)
    r2.font.bold = True
    
    r3 = p_left.add_run("TRƯỜNG ĐIỆN - ĐIỆN TỬ")
    r3.font.name = "Times New Roman"
    r3.font.size = Pt(11)
    r3.font.bold = True
    r3.font.color.rgb = RGBColor(27, 54, 93)
    
    p_line_left = cell_left.add_paragraph()
    p_line_left.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_line_left.paragraph_format.space_before = Pt(0)
    p_line_left.paragraph_format.space_after = Pt(0)
    r_dash_left = p_line_left.add_run("--------------------")
    r_dash_left.font.name = "Times New Roman"
    r_dash_left.font.size = Pt(9)
    r_dash_left.font.color.rgb = RGBColor(120, 120, 120)
    
    # Right Header: Motto
    p_right = cell_right.paragraphs[0]
    p_right.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_right.paragraph_format.space_before = Pt(0)
    p_right.paragraph_format.space_after = Pt(2)
    p_right.paragraph_format.line_spacing = 1.1
    
    r4 = p_right.add_run("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\n")
    r4.font.name = "Times New Roman"
    r4.font.size = Pt(10.5)
    r4.font.bold = True
    
    r5 = p_right.add_run("Độc lập - Tự do - Hạnh phúc")
    r5.font.name = "Times New Roman"
    r5.font.size = Pt(11)
    r5.font.bold = True
    
    p_line_right = cell_right.add_paragraph()
    p_line_right.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_line_right.paragraph_format.space_before = Pt(0)
    p_line_right.paragraph_format.space_after = Pt(0)
    r_dash_right = p_line_right.add_run("-----------------------")
    r_dash_right.font.name = "Times New Roman"
    r_dash_right.font.size = Pt(9)
    r_dash_right.font.color.rgb = RGBColor(120, 120, 120)

    # Spacing
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(14)
    p_sp.paragraph_format.space_after = Pt(0)

    # ==========================
    # TITLE OF REPORT
    # ==========================
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run("BÁO CÁO TIẾN ĐỘ THỰC HIỆN ĐỒ ÁN TỐT NGHIỆP")
    r_title.font.name = "Times New Roman"
    r_title.font.size = Pt(16)
    r_title.font.bold = True
    r_title.font.color.rgb = RGBColor(27, 54, 93)
    
    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(14)
    r_sub = p_sub.add_run("(Giai đoạn: Báo cáo định kỳ giữa kỳ / Đợt 1 – Học kỳ 1, Năm học 2026 - 2027)")
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(12)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(70, 70, 70)

    # ==========================
    # PHẦN I: THÔNG TIN CHUNG
    # ==========================
    p_sec1 = doc.add_paragraph()
    style_heading1(p_sec1)
    p_sec1.add_run("I. THÔNG TIN CHUNG VỀ SINH VIÊN VÀ ĐỀ TÀI")
    
    info_table = doc.add_table(rows=7, cols=2)
    info_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    info_table.autofit = False
    
    col_w_info = [Inches(2.1), Inches(4.2)]
    for row in info_table.rows:
        for i, w in enumerate(col_w_info):
            row.cells[i].width = w
            
    info_data = [
        ("Họ và tên sinh viên:", "Nguyễn Văn Thành"),
        ("Mã số sinh viên (MSV):", "2022602644"),
        ("Lớp / Ngành đào tạo:", "2022DHDTTTTA01 – Công nghệ kỹ thuật điện tử - viễn thông"),
        ("Khóa đào tạo:", "Đại học K17 (Niên khóa 2022 – 2026)"),
        ("Giảng viên hướng dẫn:", "TS./ThS. Phan Thị Thu Hằng"),
        ("Tên đề tài tốt nghiệp:", "Research and Development of an AIoT System for Detecting Mobile Phone Use in Examination Rooms\n(Nghiên cứu và phát triển hệ thống AIoT phát hiện sử dụng điện thoại di động trong phòng thi)"),
        ("Thời gian thực hiện đề tài:", "Từ ngày 12/10/2026 đến ngày 12/12/2026 (Theo Phiếu giao đề tài ký duyệt ngày 09/10/2026 - ĐH K17)")
    ]
    
    for idx, (label, val) in enumerate(info_data):
        row = info_table.rows[idx]
        cell_lbl, cell_val = row.cells[0], row.cells[1]
        
        bg = "F4F6F9" if idx % 2 == 1 else "FFFFFF"
        set_cell_background(cell_lbl, bg)
        set_cell_background(cell_val, bg)
        set_cell_margins(cell_lbl, top=80, bottom=80, left=100, right=100)
        set_cell_margins(cell_val, top=80, bottom=80, left=100, right=100)
        
        p0 = cell_lbl.paragraphs[0]
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        r0 = p0.add_run(label)
        r0.font.name = "Times New Roman"
        r0.font.size = Pt(11.5)
        r0.font.bold = True
        r0.font.color.rgb = RGBColor(40, 40, 40)
        
        p1 = cell_val.paragraphs[0]
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        p1.paragraph_format.line_spacing = 1.15
        r1 = p1.add_run(val)
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(11.5)
        if idx in (0, 4, 5):
            r1.font.bold = True
        if idx == 5:
            r1.font.color.rgb = RGBColor(27, 54, 93)
        else:
            r1.font.color.rgb = RGBColor(30, 30, 30)

    # ==========================
    # PHẦN II: MỤC TIÊU VÀ KẾT QUẢ DỰ KIẾN
    # ==========================
    p_sec2 = doc.add_paragraph()
    style_heading1(p_sec2)
    p_sec2.add_run("II. MỤC TIÊU VÀ KẾT QUẢ DỰ KIẾN CỦA ĐỀ TÀI")
    
    add_body_p(
        doc,
        bold_prefix="1. Mục tiêu đề tài: ",
        text="Căn cứ theo Phiếu giao đề tài Đồ án/Khóa luận tốt nghiệp đã được phê duyệt bởi Trường Điện - Điện tử (Đại học Công nghiệp Hà Nội), mục tiêu của đề tài được xác định cụ thể như sau:\n"
             "\"To research and develop an AIoT-based system that integrates artificial intelligence, computer vision, and IoT technologies to automatically monitor examination rooms and detect students using mobile phones during examinations. The system aims to provide real-time detection and alerts to support examination supervision and improve the fairness and integrity of examinations.\"\n"
             "Hệ thống tập trung giải quyết bài toán cốt lõi: Ứng dụng thị giác máy tính và phân tích tư thế ngồi thi để tự động giám sát phòng thi, vượt qua hạn chế của góc khuất (khi học sinh giấu điện thoại dưới ngăn bàn), kết hợp phát hiện trực tiếp thiết bị để đưa ra cảnh báo chính xác theo thời gian thực."
    )
    
    add_body_p(
        doc,
        bold_prefix="2. Kết quả dự kiến cần đạt được: ",
        text="\"Develop an AIoT prototype system capable of monitoring examination rooms and automatically detecting mobile phone use based on camera images. The system provides real-time alerts when suspicious mobile phone use is detected and records relevant information for monitoring and review. The system is evaluated through experimental scenarios in terms of detection accuracy, false alarm rate, and response time.\"\n"
             "Các sản phẩm bàn giao dự kiến bao gồm: (1) Mô-đun AI Cascade phân tầng phát hiện hành vi sử dụng điện thoại tối ưu trên CPU; (2) Hệ thống Backend API Service (FastAPI) lưu trữ dữ liệu và truyền phát thời gian thực (WebSocket & MJPEG Stream); (3) Giao diện Dashboard trực quan cho giám thị hỗ trợ sơ đồ bàn thi động và công cụ hiệu chỉnh chỗ ngồi; (4) Bộ số liệu thực nghiệm khoa học đánh giá độ chính xác, tỷ lệ báo động giả và thời gian phản hồi."
    )

    # ==========================
    # PHẦN III: NỘI DUNG VÀ KẾT QUẢ ĐÃ HOÀN THÀNH
    # ==========================
    p_sec3 = doc.add_paragraph()
    style_heading1(p_sec3)
    p_sec3.add_run("III. NỘI DUNG VÀ KẾT QUẢ CÔNG VIỆC ĐÃ HOÀN THÀNH (TÍNH ĐẾN 04/11/2026)")
    
    add_body_p(
        doc,
        text="Tính đến ngày 04/11/2026 (sau 3 tuần triển khai chính thức kể từ ngày 12/10/2026), sinh viên đã hoàn thành toàn diện phần nghiên cứu lý thuyết, thu thập dữ liệu và xây dựng thành công Lõi thuật toán Trí tuệ nhân tạo (AI Cascade Engine). Hiện tại, sinh viên đang chuẩn bị bắt tay vào giai đoạn xây dựng hệ thống Backend Service để tích hợp mô hình AI đã hoàn thiện. Chi tiết các nội dung đã đạt được như sau:"
    )

    # 3.1 Khảo sát & Xử lý dữ liệu
    p_sec31 = doc.add_paragraph()
    style_heading2(p_sec31)
    p_sec31.add_run("3.1. Nghiên cứu lý thuyết, Thu thập và Tiền xử lý dữ liệu (Đã hoàn thành 100%)")
    
    add_bullet_p(
        doc,
        bold_prefix="Khảo sát tổng quan và định hình giải pháp: ",
        text="Phân tích hạn chế của các phương pháp phát hiện vật thể đơn thuần (chỉ dùng YOLO/SSD tìm bounding box điện thoại): thường thất bại khi điện thoại bị che khuất dưới hộc bàn hoặc bị nhầm lẫn với máy tính Casio, hộp bút. Do đó, sinh viên đã lựa chọn giải pháp Nhận diện Cảnh báo Phân cấp (Cascade Pipeline) kết hợp ước lượng tư thế đa người (Multi-person Pose Estimation) với nhận diện cục bộ (Smart ROI Crop)."
    )
    add_bullet_p(
        doc,
        bold_prefix="Thu thập và chuẩn hóa tập dữ liệu: ",
        text="Đã thu thập và tiền xử lý bộ dữ liệu STBD-08 (8.884 ảnh, 267.888 nhãn người ở góc quay trước lớp) để làm mẫu âm tính khó (phân biệt học sinh cúi đầu viết bài, đọc sách với hành vi dùng điện thoại) và bộ dữ liệu CCTV Phone (253 ảnh thực tế từ camera góc cao sau lớp học)."
    )
    add_bullet_p(
        doc,
        bold_prefix="Khắc phục triệt để hiện tượng rò rỉ dữ liệu (Data Leakage): ",
        text="Đã phát triển kịch bản repartition_cctv.py nhằm chia lại bộ dữ liệu CCTV theo phòng học độc lập: Phòng 1, 2, 3 dùng cho huấn luyện/fine-tune; Phòng 4 (chưa từng xuất hiện trong tập train) dùng làm tập kiểm thử độc lập (Test Set), bảo đảm tính khách quan và khoa học khi đánh giá."
    )

    # 3.2 Hiện thực AI Cascade Engine
    p_sec32 = doc.add_paragraph()
    style_heading2(p_sec32)
    p_sec32.add_run("3.2. Nghiên cứu và Hiện thực thuật toán AI Cascade 3 tầng (Đã hoàn thành 100%)")
    
    add_body_p(
        doc,
        text="Sinh viên đã tập trung hoàn thiện trọn vẹn Lõi trí tuệ nhân tạo (AI Engine) của đề tài. Pipeline xử lý phân cấp 3 tầng đã được hiện thực và kiểm thử độc lập thành công trên mã nguồn Python:"
    )
    
    add_bullet_p(
        doc,
        bold_prefix="Mức 0 – Định vị chỗ ngồi & Theo vết (Tracking & Seat Mapping): ",
        text="Ứng dụng mô hình YOLOv8n-pose phát hiện 17 điểm khung xương (COCO keypoints) của toàn bộ học sinh kết hợp bộ theo vết ByteTrack duy trì track_id ổn định theo thời gian. Xác định Điểm neo chỗ ngồi (Seat Anchor) từ trung điểm hai vai và vùng ngực/bụng trên, áp dụng thuật toán Point-in-Polygon (cv2.pointPolygonTest) để ánh xạ chính xác sinh viên vào từng ô bàn thi tương ứng trên mặt phẳng camera."
    )
    add_bullet_p(
        doc,
        bold_prefix="Mức 1 – Đánh giá tư thế nghi ngờ (Cảnh báo Vàng - SUSPICIOUS): ",
        text="Xây dựng bộ quy tắc đặc trưng thích ứng theo góc lắp đặt camera (Camera Profile):\n"
             "• Chế độ FRONT_VIEW (Góc trước/Webcam): Đánh giá tỷ lệ cúi đầu so với vai (R_front < 0.38) kết hợp phân tích vị trí hai cổ tay chụm hẹp hoặc giấu dưới mặt bàn.\n"
             "• Chế độ REAR_VIEW (Góc sau/CCTV): Đánh giá độ gập đầu/rụt cổ (R_rear < 0.65) kết hợp khuỷu tay khép vào trước thân.\n"
             "• Cửa sổ thời gian (Time-Window Tracking) kết hợp bộ lọc trễ (Hysteresis): Tư thế nghi ngờ phải duy trì tích lũy liên tục vượt ngưỡng X giây (mặc định 3.0s) mới kích hoạt trạng thái Vàng, loại trừ triệt để hành động cúi đầu nhặt bút hoặc thay đổi tư thế ngẫu nhiên."
    )
    add_bullet_p(
        doc,
        bold_prefix="Mức 2 – Xác nhận thiết bị di động (Cảnh báo Đỏ - VIOLATION): ",
        text="Chỉ kích hoạt khi một vị trí bàn thi đang ở Mức 1 (Vàng). Hệ thống tự động cắt vùng ảnh thông minh (Smart ROI Crop) bao quanh bàn tay/ngực trước và phóng to đưa vào mô hình YOLOv8n tìm nhãn cell phone. Áp dụng cơ chế xác nhận đa khung hình (phone_hits >= 2) để loại trừ lóe sáng nhiễu trước khi chính thức chuyển sang trạng thái VIOLATION (Đỏ) và kích hoạt chụp ảnh bằng chứng."
    )
    add_bullet_p(
        doc,
        bold_prefix="Tối ưu hóa hiệu năng CPU (Frame Skipping & Cascade Bypass): ",
        text="Áp dụng kỹ thuật nhảy khung hình (Frame Skipping, mặc định xử lý 1 frame mỗi k=3 frame) và chỉ kích hoạt Mức 2 khi có nghi ngờ ở Mức 1. Giải pháp này giúp hệ thống giảm trên 65% tải tính toán, chạy mượt mà 15-20 FPS trên CPU máy tính phổ thông (như AMD Ryzen 7 / Intel Core i5/i7) mà không bắt buộc có GPU đắt tiền."
    )
    add_bullet_p(
        doc,
        bold_prefix="Kết quả kiểm thử tự động cho AI Engine: ",
        text="Đã xây dựng bộ 23 trường hợp kiểm thử tự động (Unit Tests) với pytest chuyên biệt cho toàn bộ các mô-đun AI (test_seat_mapper, test_pose_analyzer, test_phone_detector, test_cascade_engine, test_repartition_cctv). Kết quả: 23/23 test cases đều PASSED 100%, bảo đảm độ tin cậy tuyệt đối về mặt logic toán học và thuật toán."
    )

    # 3.3 Chuẩn bị bắt tay vào Backend
    p_sec33 = doc.add_paragraph()
    style_heading2(p_sec33)
    p_sec33.add_run("3.3. Thiết kế Kiến trúc Backend & Chuẩn bị Tích hợp Hệ thống (Đang bắt đầu triển khai)")
    
    add_body_p(
        doc,
        text="Sau khi hoàn thành và nghiệm thu độc lập lõi thuật toán AI Cascade Engine ở mục 3.2, sinh viên đang chuẩn bị bắt tay vào bước 3.3 với các công việc đã được hoàn thiện khâu phân tích thiết kế:"
    )
    add_bullet_p(
        doc,
        bold_prefix="Đặc tả kiến trúc Backend API: ",
        text="Lựa chọn framework Python FastAPI để đồng nhất ngôn ngữ với mô hình AI, tránh overhead liên tiến trình. Đã phác thảo lược đồ dữ liệu cơ sở dữ liệu (Database Schema) bao gồm 3 bảng quan hệ: classrooms (quản lý phòng thi và tham số cấu hình), seats (tọa độ đa giác chuẩn hóa của từng bàn), và violation_logs (nhật ký vi phạm, độ tin cậy và đường dẫn ảnh bằng chứng)."
    )
    add_bullet_p(
        doc,
        bold_prefix="Thiết kế cơ chế giao tiếp thời gian thực: ",
        text="Lên kế hoạch thiết lập kênh truyền Native WebSocket (/ws/classrooms/{id}) để phát gói tin SEAT_STATE_CHANGED khi trạng thái bàn thi biến động, cùng luồng Multipart MJPEG Streamer (/api/stream) để truyền trực tiếp video có vẽ lớp phủ AI Overlay sang giao diện giám thị."
    )

    # Table of AI Unit Test Results
    p_tbl_lbl = doc.add_paragraph()
    p_tbl_lbl.paragraph_format.space_before = Pt(6)
    p_tbl_lbl.paragraph_format.space_after = Pt(2)
    r_tl = p_tbl_lbl.add_run("Bảng 1: Kết quả kiểm thử tự động các mô-đun Trí tuệ nhân tạo (AI Engine)")
    r_tl.font.name = "Times New Roman"
    r_tl.font.size = Pt(11)
    r_tl.font.bold = True
    r_tl.font.color.rgb = RGBColor(27, 54, 93)

    test_headers = ["STT", "Mô-đun kiểm thử", "Nội dung kiểm thử chính", "Số Test", "Kết quả"]
    test_widths = [Inches(0.6), Inches(1.8), Inches(2.7), Inches(0.7), Inches(0.8)]
    table_test = create_table_styled(doc, rows=6, cols=5, col_widths=test_widths, col_headers=test_headers)
    
    test_data = [
        ("1", "test_seat_mapper.py", "Thuật toán Seat Anchor và Point-in-Polygon ánh xạ vị trí bàn thi", "2", "PASSED (100%)"),
        ("2", "test_pose_analyzer.py", "Quy tắc tư thế FRONT_VIEW, REAR_VIEW và Time-Window Tracking", "10", "PASSED (100%)"),
        ("3", "test_phone_detector.py", "Thuật toán Smart ROI Crop và nhận diện điện thoại YOLOv8n", "5", "PASSED (100%)"),
        ("4", "test_cascade_engine.py", "Quy trình chuyển đổi trạng thái Cascade (Bình thường → Vàng → Đỏ)", "4", "PASSED (100%)"),
        ("5", "test_repartition_cctv.py", "Kịch bản phân chia tập dữ liệu CCTV theo phòng học chống rò rỉ", "2", "PASSED (100%)"),
    ]
    
    aligns_test = [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER]
    for idx, d in enumerate(test_data):
        row = table_test.rows[idx + 1]
        for c_idx, val in enumerate(d):
            row.cells[c_idx].text = val
        bg = "F9FAFB" if idx % 2 == 1 else "FFFFFF"
        style_data_row(row, bg_color=bg, align_list=aligns_test)
        cell_status = row.cells[4]
        for r in cell_status.paragraphs[0].runs:
            r.font.bold = True
            r.font.color.rgb = RGBColor(0, 130, 0)
            
    p_t_summary = doc.add_paragraph()
    p_t_summary.paragraph_format.space_before = Pt(4)
    p_t_summary.paragraph_format.space_after = Pt(8)
    r_ts = p_t_summary.add_run("=> Tổng kết: 23/23 unit tests cho toàn bộ Lõi thuật toán AI đạt tỷ lệ thành công 100%.")
    r_ts.font.name = "Times New Roman"
    r_ts.font.size = Pt(11.5)
    r_ts.font.bold = True
    r_ts.font.italic = True
    r_ts.font.color.rgb = RGBColor(0, 102, 0)

    # ==========================
    # PHẦN IV: HÌNH ẢNH MINH CHỨNG THỰC NGHIỆM
    # ==========================
    p_sec4 = doc.add_paragraph()
    style_heading1(p_sec4)
    p_sec4.add_run("IV. HÌNH ẢNH MINH CHỨNG THỰC NGHIỆM LÕI THUẬT TOÁN AI")
    
    add_body_p(
        doc,
        text="Trong quá trình kiểm thử độc lập mô-đun AI Cascade Engine trên luồng video và camera mô phỏng, thuật toán đã nhận diện thành công tư thế cúi đầu nghi ngờ và phát hiện chính xác hành vi sử dụng điện thoại tại bàn thi. Dưới đây là ảnh chụp bằng chứng vi phạm thực nghiệm được mô hình AI tự động trích xuất:"
    )
    
    snapshot_path = os.path.abspath("storage/snapshots/room1_seat14_1793117932810.jpg")
    if os.path.exists(snapshot_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(2)
        run_img = p_img.add_run()
        run_img.add_picture(snapshot_path, width=Inches(4.5))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(10)
        r_cap = p_cap.add_run("Hình 1: Ảnh chụp thực nghiệm từ lõi AI Cascade Engine khi phát hiện sinh viên sử dụng điện thoại\n(Thử nghiệm phát hiện tại ô bàn thi số 14 – Thuật toán kích hoạt thành công Mức 1 và Mức 2)")
        r_cap.font.name = "Times New Roman"
        r_cap.font.size = Pt(10.5)
        r_cap.font.italic = True
        r_cap.font.color.rgb = RGBColor(70, 70, 70)
    else:
        add_body_p(doc, italic_note="(Ảnh snapshot được lưu trữ trong thư mục storage/snapshots/)")

    # ==========================
    # PHẦN V: BẢNG SO SÁNH TIẾN ĐỘ THỰC TẾ
    # ==========================
    p_sec5 = doc.add_paragraph()
    style_heading1(p_sec5)
    p_sec5.add_run("V. BẢNG SO SÁNH TIẾN ĐỘ THỰC TẾ SO VỚI KẾ HOẠCH ĐÃ ĐỀ RA")
    
    add_body_p(
        doc,
        text="Tổng thời gian thực hiện đề tài là 9 tuần (từ ngày 12/10/2026 đến ngày 12/12/2026). Dưới đây là bảng đối chiếu chi tiết tiến độ thực hiện tính đến thời điểm báo cáo giữa kỳ ngày 04/11/2026 (Tuần thứ 4):"
    )
    
    plan_headers = ["STT", "Nội dung công việc chính", "Thời gian dự kiến", "Thời gian thực tế", "Trạng thái", "Tỷ lệ (%)"]
    plan_widths = [Inches(0.5), Inches(2.3), Inches(1.2), Inches(1.2), Inches(1.1), Inches(0.7)]
    table_plan = create_table_styled(doc, rows=8, cols=6, col_widths=plan_widths, col_headers=plan_headers)
    
    plan_data = [
        ("1", "Nghiên cứu cơ sở lý thuyết, khảo sát tài liệu và thu thập tập dữ liệu (STBD-08, CCTV)", "Tuần 1 - 2\n(12/10 - 25/10)", "Tuần 1 - 2\n(12/10 - 25/10)", "Đã hoàn thành", "100%"),
        ("2", "Thiết kế kiến trúc hệ thống, phân chia tập dữ liệu độc lập (chống Data Leakage)", "Tuần 2\n(19/10 - 25/10)", "Tuần 2\n(20/10 - 24/10)", "Đã hoàn thành", "100%"),
        ("3", "Hiện thực lõi AI Cascade Engine (Mức 0: Seat Map, Mức 1: Pose, Mức 2: Smart Crop)", "Tuần 3 - 4\n(26/10 - 08/11)", "Tuần 3 - 4\n(26/10 - 03/11)", "Đã hoàn thành", "100%"),
        ("4", "Xây dựng Backend REST API, WebSocket thời gian thực và kết nối Database", "Tuần 4 - 5\n(02/11 - 15/11)", "Tuần 4\n(Bắt đầu từ 04/11)", "Chuẩn bị bắt tay", "10%"),
        ("5", "Phát triển Web Dashboard Frontend, sơ đồ lớp CSS Grid và công cụ Seat Calibration", "Tuần 5 - 6\n(09/11 - 22/11)", "Chưa đến hạn", "Chưa thực hiện", "0%"),
        ("6", "Đánh giá thực nghiệm định lượng toàn diện (Accuracy, False Alarm, Response Time)", "Tuần 6 - 7\n(16/11 - 29/11)", "Chưa đến hạn", "Chưa thực hiện", "0%"),
        ("7", "Hoàn thiện báo cáo thuyết minh ĐATN, slide thuyết trình và chuẩn bị bảo vệ", "Tuần 8 - 9\n(30/11 - 12/12)", "Đang chuẩn bị", "Đang lập đề cương", "10%"),
    ]
    
    aligns_plan = [WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.CENTER]
    for idx, d in enumerate(plan_data):
        row = table_plan.rows[idx + 1]
        for c_idx, val in enumerate(d):
            row.cells[c_idx].text = val
        bg = "F9FAFB" if idx % 2 == 1 else "FFFFFF"
        style_data_row(row, bg_color=bg, align_list=aligns_plan)
        
        c_status = row.cells[4]
        for r in c_status.paragraphs[0].runs:
            if "Đã hoàn thành" in d[4]:
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 120, 0)
            elif "Chuẩn bị" in d[4]:
                r.font.bold = True
                r.font.color.rgb = RGBColor(180, 100, 0)
            elif "Chưa thực hiện" in d[4]:
                r.font.color.rgb = RGBColor(120, 120, 120)
                
    p_ev_rate = doc.add_paragraph()
    p_ev_rate.paragraph_format.space_before = Pt(6)
    p_ev_rate.paragraph_format.space_after = Pt(6)
    r_ev = p_ev_rate.add_run("=> Đánh giá chung về tiến độ: Sau 3 tuần triển khai, sinh viên đã hoàn thành khoảng 45% – 50% tổng khối lượng công việc của đề tài. Tiến độ thực tế hoàn toàn bám sát kế hoạch đề ra, hoàn thành đúng hạn phần việc phức tạp nhất về mặt thuật toán AI.")
    r_ev.font.name = "Times New Roman"
    r_ev.font.size = Pt(11.5)
    r_ev.font.bold = True
    r_ev.font.color.rgb = RGBColor(27, 54, 93)

    # ==========================
    # PHẦN VI: KHÓ KHĂN VÀ GIẢI PHÁP
    # ==========================
    p_sec6 = doc.add_paragraph()
    style_heading1(p_sec6)
    p_sec6.add_run("VI. NHỮNG KHÓ KHĂN, VƯỚNG MẮC VÀ GIẢI PHÁP ĐÃ XỬ LÝ")
    
    add_bullet_p(
        doc,
        bold_prefix="1. Vấn đề thiết bị di động bị che giấu ở góc khuất (dưới ngăn bàn): ",
        text="Thực tế trong các phòng thi, thí sinh thường giấu điện thoại dưới hộc bàn hoặc đùi, camera không thể nhìn thấy vật thể để nhận diện trực tiếp.\n"
             "• Giải pháp đã áp dụng: Thiết kế cơ chế cảnh báo 2 mức độc lập. Mức 1 tập trung phân tích tư thế cúi đầu và khoảng cách hai cổ tay khép lại hướng vào hộc bàn duy trì trong cửa sổ thời gian X giây. Hệ thống vẫn kịp thời cảnh báo mức NGHI NGỜ (Màu Vàng) để giám thị trực tiếp tới vị trí bàn thi kiểm tra, khắc phục triệt để nhược điểm của các camera AI truyền thống."
    )
    add_bullet_p(
        doc,
        bold_prefix="2. Hiện tượng vật thể nhỏ (Small Object Detection) trong ảnh CCTV: ",
        text="Từ camera góc cao phía sau lớp học, kích thước điện thoại chỉ chiếm diện tích rất nhỏ (khoảng 23×23 pixels), nếu đưa toàn bộ khung hình Full HD vào mô hình YOLO thông thường sẽ bị suy giảm mạnh độ chính xác phát hiện.\n"
             "• Giải pháp đã áp dụng: Xây dựng cơ chế Smart ROI Crop. Khi Mức 1 phát hiện tư thế nghi ngờ, hệ thống lấy tọa độ cổ tay/ngực làm tâm, cắt phóng to vùng ảnh cục bộ kích thước tối thiểu 160×160 pixels trước khi đưa vào mô hình YOLOv8n, nâng cao đáng kể Recall và Precision phát hiện điện thoại."
    )
    add_bullet_p(
        doc,
        bold_prefix="3. Tối ưu hóa thuật toán chạy trên CPU phổ thông: ",
        text="Việc chạy đồng thời mô hình Pose Estimation và Object Detection trên nhiều đối tượng có thể làm suy giảm tốc độ xử lý nếu không có GPU rời.\n"
             "• Giải pháp đã áp dụng: Áp dụng kỹ thuật Frame Skipping (nhảy khung hình, xử lý 1 frame mỗi k=3 frame) kết hợp kiến trúc Cascade (Mức 2 chỉ kích hoạt khi Mức 1 cảnh báo). Nhờ đó, tốc độ xử lý đạt 15-20 FPS ổn định trên CPU máy tính thông thường."
    )

    # ==========================
    # PHẦN VII: KẾ HOẠCH TRIỂN KHAI TIẾP THEO
    # ==========================
    p_sec7 = doc.add_paragraph()
    style_heading1(p_sec7)
    p_sec7.add_run("VII. KẾ HOẠCH CÔNG VIỆC TRONG GIAI ĐOẠN TIẾP THEO (04/11/2026 – 12/12/2026)")
    
    add_body_p(
        doc,
        text="Để hoàn thành toàn bộ hệ thống theo đúng cam kết trong Phiếu giao đề tài, trong 6 tuần còn lại sinh viên sẽ triển khai kế hoạch cụ thể như sau:"
    )
    
    add_bullet_p(
        doc,
        bold_prefix="Tuần 4 – Tuần 5 (Từ 04/11 đến 15/11/2026) – Trọng tâm trước mắt: ",
        text="Bắt tay triển khai xây dựng hệ thống Backend Service bằng FastAPI:\n"
             "• Thiết kế và khởi tạo cơ sở dữ liệu (PostgreSQL/SQLite) cho phòng thi, sơ đồ bàn ghế và lưu trữ nhật ký vi phạm.\n"
             "• Xây dựng các REST API điều khiển (CRUD phòng thi, bắt đầu/kết thúc giám sát, cấu hình bàn học).\n"
             "• Tích hợp AI Cascade Engine vào tiến trình chạy ngầm (AI Worker), hiện thực luồng Multipart MJPEG Streamer và WebSocket phát sự kiện thời gian thực."
    )
    add_bullet_p(
        doc,
        bold_prefix="Tuần 5 – Tuần 6 (Từ 16/11 đến 22/11/2026): ",
        text="Phát triển Giao diện Web Dashboard (React + TypeScript + TailwindCSS), hiển thị song song luồng Live Video AI Overlay và Sơ đồ lưới bàn thi CSS Grid 4 màu, tích hợp công cụ hiệu chỉnh tọa độ bàn học (Seat Calibration Modal)."
    )
    add_bullet_p(
        doc,
        bold_prefix="Tuần 7 (Từ 23/11 đến 29/11/2026): ",
        text="Thử nghiệm hệ thống với Camera IP (RTSP) góc cao; thu thập video kịch bản mô phỏng phòng thi và tiến hành đo đạc các chỉ số khoa học: Độ chính xác phát hiện (Precision/Recall), Tỷ lệ báo động giả (False Alarm Rate) và Thời gian đáp ứng (Response Time)."
    )
    add_bullet_p(
        doc,
        bold_prefix="Tuần 8 – Tuần 9 (Từ 30/11 đến 12/12/2026): ",
        text="Hoàn thiện toàn văn Thuyết minh Đồ án tốt nghiệp theo quy chuẩn định dạng của HaUI; thiết kế slide báo cáo, dựng video clip demo và chuẩn bị bảo vệ chính thức trước Hội đồng chấm ĐATN."
    )

    # ==========================
    # PHẦN VIII: ĐỀ XUẤT, KIẾN NGHỊ VỚI GVHD
    # ==========================
    p_sec8 = doc.add_paragraph()
    style_heading1(p_sec8)
    p_sec8.add_run("VIII. ĐỀ XUẤT, KIẾN NGHỊ VỚI GIẢNG VIÊN HƯỚNG DẪN")
    
    add_bullet_p(
        doc,
        bold_prefix="Về thuật toán AI đã hoàn thiện: ",
        text="Kính mong Giảng viên hướng dẫn TS./ThS. Phan Thị Thu Hằng xem xét, cho ý kiến nhận xét về bộ quy tắc phân tích tư thế Mức 1 (FRONT_VIEW / REAR_VIEW) và cơ chế Time-Window Tracking mà sinh viên đã xây dựng."
    )
    add_bullet_p(
        doc,
        bold_prefix="Về kế hoạch triển khai Backend và thử nghiệm: ",
        text="Kính xin ý kiến cô về cấu trúc cơ sở dữ liệu và định hướng tích hợp Backend sắp tới; đồng thời xin ý kiến về điều kiện mượn phòng học thực hành để thử nghiệm kết nối Camera IP thực tế trong các tuần tới."
    )

    # ==========================
    # PHẦN IX: XÁC NHẬN CỦA CÁC BÊN
    # ==========================
    p_sec9 = doc.add_paragraph()
    style_heading1(p_sec9)
    p_sec9.add_run("IX. XÁC NHẬN CỦA CÁC BÊN")
    
    p_sp_end = doc.add_paragraph()
    p_sp_end.paragraph_format.space_before = Pt(6)
    p_sp_end.paragraph_format.space_after = Pt(0)
    
    sign_table = doc.add_table(rows=2, cols=2)
    sign_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    sign_table.autofit = False
    sign_table.rows[0].cells[0].width = Inches(3.2)
    sign_table.rows[0].cells[1].width = Inches(3.2)
    sign_table.rows[1].cells[0].width = Inches(3.2)
    sign_table.rows[1].cells[1].width = Inches(3.2)
    
    # Left Cell: GVHD
    c_gv_title = sign_table.cell(0, 0)
    p_gvt = c_gv_title.paragraphs[0]
    p_gvt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_gvt1 = p_gvt.add_run("Ý KIẾN CỦA GIẢNG VIÊN HƯỚNG DẪN\n")
    r_gvt1.font.name = "Times New Roman"
    r_gvt1.font.size = Pt(11.5)
    r_gvt1.font.bold = True
    r_gvt2 = p_gvt.add_run("(Nhận xét về tiến độ và thái độ thực hiện)")
    r_gvt2.font.name = "Times New Roman"
    r_gvt2.font.size = Pt(10)
    r_gvt2.font.italic = True
    
    c_gv_space = sign_table.cell(1, 0)
    p_gvs = c_gv_space.paragraphs[0]
    p_gvs.paragraph_format.space_before = Pt(60) # space for signature
    p_gvs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_gvn = p_gvs.add_run("TS./ThS. Phan Thị Thu Hằng")
    r_gvn.font.name = "Times New Roman"
    r_gvn.font.size = Pt(12)
    r_gvn.font.bold = True

    # Right Cell: Sinh viên
    c_sv_title = sign_table.cell(0, 1)
    p_svt = c_sv_title.paragraphs[0]
    p_svt.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_svd = p_svt.add_run("Hà Nội, ngày 04 tháng 11 năm 2026\n")
    r_svd.font.name = "Times New Roman"
    r_svd.font.size = Pt(11)
    r_svd.font.italic = True
    r_svt1 = p_svt.add_run("SINH VIÊN BÁO CÁO\n")
    r_svt1.font.name = "Times New Roman"
    r_svt1.font.size = Pt(11.5)
    r_svt1.font.bold = True
    r_svt2 = p_svt.add_run("(Ký và ghi rõ họ tên)")
    r_svt2.font.name = "Times New Roman"
    r_svt2.font.size = Pt(10)
    r_svt2.font.italic = True
    
    c_sv_space = sign_table.cell(1, 1)
    p_svs = c_sv_space.paragraphs[0]
    p_svs.paragraph_format.space_before = Pt(60) # space for signature
    p_svs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_svn = p_svs.add_run("Nguyễn Văn Thành")
    r_svn.font.name = "Times New Roman"
    r_svn.font.size = Pt(12)
    r_svn.font.bold = True

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    print(f"Updated Progress Report successfully written to: {output_path}")

if __name__ == "__main__":
    out_file = os.path.abspath("docs/Bao_Cao_Tien_Do_Do_An_Tot_Nghiep_Nguyen_Van_Thanh.docx")
    build_progress_report(out_file)
