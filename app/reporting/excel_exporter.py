"""Exportador de informes Excel (.xlsx) tolerante a desconfiguración de fecha/hora."""

import math
import os
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape

from app.config import PROCESS_MODELS
from app.utils import safe_datetime_now, safe_iso_timestamp, safe_zip_datetime_tuple

_INVALID_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xml_safe_text(val):
    """Elimina caracteres de control inválidos en XML 1.0 y escapa entidades."""
    txt = "" if val is None else str(val)
    txt = _INVALID_XML_CHARS_RE.sub("", txt)
    return xml_escape(txt)


def _col_letter(col_idx_1based):
    """Convierte índice de columna 1-based a letra Excel (1 -> A, 2 -> B...)."""
    result = ""
    n = int(col_idx_1based)
    while n > 0:
        n, rem = divmod(n - 1, 26)
        result = chr(65 + rem) + result
    return result


def _zip_write_safe(zf, arcname, data_bytes, date_time_tuple):
    """
    Escribe una entrada en ZipFile usando ZipInfo explícito con timestamp DOS válido (1980..2107).
    Evita fallos por 'ZIP does not support timestamps before 1980' cuando el reloj del PC falla.
    """
    zinfo = zipfile.ZipInfo(filename=arcname, date_time=date_time_tuple)
    zinfo.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(zinfo, data_bytes)


def _write_xlsx_fallback(filepath, sheets_data):
    """
    Genera un archivo .xlsx válido (OpenXML) sin dependencias externas y seguro ante
    cualquier configuración de fecha/hora del sistema operativo.
    sheets_data: lista de tuplas (sheet_title, rows_list_of_lists).
    """
    parent_dir = os.path.dirname(os.path.abspath(filepath))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    zip_dt = safe_zip_datetime_tuple()
    now_iso = safe_iso_timestamp()

    content_types_overrides = []
    rel_entries = []
    sheet_entries = []
    sheet_xml_files = {}

    for idx, (raw_title, rows) in enumerate(sheets_data, start=1):
        safe_title = "".join(ch for ch in str(raw_title) if ch not in r"[]:*?/\\")[:31] or f"Hoja{idx}"
        sheet_path = f"xl/worksheets/sheet{idx}.xml"
        r_id = f"rId{idx}"

        content_types_overrides.append(
            f'<Override PartName="/{sheet_path}" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        rel_entries.append(
            f'<Relationship Id="{r_id}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )
        sheet_entries.append(
            f'<sheet name="{_xml_safe_text(safe_title)}" sheetId="{idx}" r:id="{r_id}"/>'
        )

        row_xml_parts = []
        for r_idx, row_vals in enumerate(rows, start=1):
            cell_xml_parts = []
            for c_idx, val in enumerate(row_vals, start=1):
                coord = f"{_col_letter(c_idx)}{r_idx}"
                if isinstance(val, bool):
                    cell_xml_parts.append(f'<c r="{coord}" t="b"><v>{1 if val else 0}</v></c>')
                elif isinstance(val, (int, float)):
                    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                        txt = _xml_safe_text(val)
                        cell_xml_parts.append(f'<c r="{coord}" t="inlineStr"><is><t>{txt}</t></is></c>')
                    else:
                        cell_xml_parts.append(f'<c r="{coord}"><v>{val}</v></c>')
                else:
                    txt = _xml_safe_text(val)
                    cell_xml_parts.append(
                        f'<c r="{coord}" t="inlineStr"><is><t xml:space="preserve">{txt}</t></is></c>'
                    )
            row_xml_parts.append(f'<row r="{r_idx}">{"".join(cell_xml_parts)}</row>')

        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
            '</worksheet>'
        )
        sheet_xml_files[sheet_path] = sheet_xml.encode("utf-8")

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/docProps/core.xml" '
        'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        f'{"".join(content_types_overrides)}'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" '
        'Target="docProps/app.xml"/>'
        '</Relationships>'
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{"".join(sheet_entries)}</sheets>'
        '</workbook>'
    )

    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(rel_entries)}'
        '<Relationship Id="rId99" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        '</Relationships>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="2"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        '</styleSheet>'
    )

    core_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        '<dc:title>Informe de Inspección de Fibra de Alpaca</dc:title>'
        '<dc:creator>Sistema de Inspección de Fibra de Alpaca</dc:creator>'
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now_iso}</dcterms:created>'
        '</cp:coreProperties>'
    )

    app_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>Sistema de Inspección de Fibra de Alpaca</Application>'
        '</Properties>'
    )

    with zipfile.ZipFile(filepath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        _zip_write_safe(zf, "[Content_Types].xml", content_types_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "_rels/.rels", root_rels_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "xl/workbook.xml", workbook_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "xl/_rels/workbook.xml.rels", workbook_rels_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "xl/styles.xml", styles_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "docProps/core.xml", core_xml.encode("utf-8"), zip_dt)
        _zip_write_safe(zf, "docProps/app.xml", app_xml.encode("utf-8"), zip_dt)
        for path_in_zip, data_bytes in sheet_xml_files.items():
            _zip_write_safe(zf, path_in_zip, data_bytes, zip_dt)

    return filepath


def _try_write_with_openpyxl(filepath, summary_rows, event_rows, headers):
    """Intenta exportar usando openpyxl con estilos; falla limpiamente si no está o si el reloj rompe ZIP."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = openpyxl.Workbook()
    ws_res = wb.active
    ws_res.title = "Resumen_Inspeccion"

    title_font = Font(name="Calibri", size=14, bold=True, color="1F2328")
    meta_font = Font(name="Calibri", size=10, italic=True, color="57606A")
    hdr_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    hdr_fill = PatternFill(start_color="1F2328", end_color="1F2328", fill_type="solid")
    zebra_fill = PatternFill(start_color="F6F8FA", end_color="F6F8FA", fill_type="solid")

    for r_idx, r_vals in enumerate(summary_rows, start=1):
        ws_res.append(r_vals)
        if r_idx == 1:
            ws_res.cell(row=r_idx, column=1).font = title_font
        elif r_idx == 2:
            ws_res.cell(row=r_idx, column=1).font = meta_font
            ws_res.cell(row=r_idx, column=2).font = meta_font
        elif r_idx == 4:
            for c_idx in range(1, len(headers) + 1):
                cell = ws_res.cell(row=r_idx, column=c_idx)
                cell.font = hdr_font
                cell.fill = hdr_fill
                cell.alignment = Alignment(
                    horizontal="center" if c_idx in (3, 7, 8, 10) else "left", vertical="center"
                )
        elif r_idx > 4 and r_vals:
            for c_idx in range(1, len(headers) + 1):
                cell = ws_res.cell(row=r_idx, column=c_idx)
                if r_idx % 2 == 1:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(
                    horizontal="center" if c_idx in (3, 7, 8, 10) else "left", vertical="center"
                )

    col_widths = [16, 20, 15, 9, 15, 22, 18, 15, 20, 18, 20, 14, 21]
    for idx, width in enumerate(col_widths, start=1):
        ws_res.column_dimensions[_col_letter(idx)].width = width

    ws_ev = wb.create_sheet(title="Eventos_Sesion")
    for r_idx, r_vals in enumerate(event_rows, start=1):
        ws_ev.append(r_vals)
        if r_idx == 1:
            ws_ev.cell(row=r_idx, column=1).font = title_font
        elif r_idx == 4:
            for c_idx in range(1, 4):
                cell = ws_ev.cell(row=r_idx, column=c_idx)
                cell.font = hdr_font
                cell.fill = hdr_fill

    ws_ev.column_dimensions["A"].width = 18
    ws_ev.column_dimensions["B"].width = 68
    ws_ev.column_dimensions["C"].width = 22

    # Verificar rango ZIP válido antes de invocar wb.save() si el reloj está fuera de 1980..2107
    now_dt = safe_datetime_now()
    if now_dt.year < 1980 or now_dt.year > 2107:
        raise ValueError("Reloj fuera del rango ZIP DOS (1980-2107); usando escritor seguro.")

    wb.save(filepath)
    return filepath


def escribir_reporte_excel(filepath, procesos_lista, eventos_por_proceso=None, finalized_at=""):
    """Escribe un informe Excel (.xlsx) limpio y ordenado con hojas de Resumen y Eventos."""
    parent_dir = os.path.dirname(os.path.abspath(filepath))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    cierre_str = finalized_at or safe_datetime_now().strftime("%Y-%m-%d %H:%M:%S")

    headers = [
        "Proceso",
        "Operario",
        "Cantidad Fibra",
        "Unidad",
        "Calidad",
        "Estado Fibra",
        "Frames Analizados",
        "Máx. en Frame",
        "Tipo Imperfección",
        "Cantidad Contada",
        "Homogeneidad",
        "Votos A/M/B",
        "Última Actualización",
    ]

    summary_rows = [
        ["INFORME DE INSPECCIÓN DE FIBRA DE ALPACA", "", "", "", "", "", "", "", "", "", "", "", ""],
        ["Fecha de Cierre de Sesión", cierre_str, "", "", "", "", "", "", "", "", "", "", ""],
        [],
        headers,
    ]

    for p in procesos_lista:
        for row_dict in p.to_rows():
            summary_rows.append([row_dict.get(col, "") for col in headers])

    event_rows = [
        ["INFORME DE INSPECCIÓN — BITÁCORA DE EVENTOS", "", ""],
        ["Fecha de Cierre de Sesión", cierre_str, ""],
        [],
        ["Proceso", "Hora y Detalle", "Operario"],
    ]
    for p in procesos_lista:
        p_label = PROCESS_MODELS.get(p.process_key, {}).get("short_label", p.process_key)
        evs = (eventos_por_proceso or {}).get(p.process_key, p.eventos[-40:])
        for ev in evs:
            event_rows.append([p_label, str(ev), p.operario])

    try:
        return _try_write_with_openpyxl(filepath, summary_rows, event_rows, headers)
    except Exception:
        return _write_xlsx_fallback(
            filepath,
            [
                ("Resumen_Inspeccion", summary_rows),
                ("Eventos_Sesion", event_rows),
            ],
        )
