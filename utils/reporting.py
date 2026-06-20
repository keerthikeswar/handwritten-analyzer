from datetime import datetime
from io import BytesIO

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


def build_prediction_pdf(
    image: Image.Image,
    predicted_label: str,
    confidence: float,
    top_predictions: list[tuple[str, float]],
    model_name: str,
) -> bytes:
    buffer = BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter

    pdf.setFillColor(colors.HexColor("#0F172A"))
    pdf.rect(0, 0, width, height, fill=True, stroke=False)
    pdf.setFillColor(colors.HexColor("#06B6D4"))
    pdf.setFont("Helvetica-Bold", 20)
    pdf.drawString(0.75 * inch, height - 0.9 * inch, "Handwritten Character Recognition Report")

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica", 11)
    lines = [
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Predicted Character: {predicted_label}",
        f"Confidence Score: {confidence:.2%}",
        f"Model Used: {model_name}",
    ]
    y = height - 1.35 * inch
    for line in lines:
        pdf.drawString(0.75 * inch, y, line)
        y -= 0.28 * inch

    img_buffer = BytesIO()
    image.convert("RGB").resize((160, 160)).save(img_buffer, format="PNG")
    img_buffer.seek(0)
    pdf.drawInlineImage(Image.open(img_buffer), 0.75 * inch, height - 4.45 * inch, 1.8 * inch, 1.8 * inch)

    pdf.setFillColor(colors.HexColor("#8B5CF6"))
    pdf.setFont("Helvetica-Bold", 13)
    pdf.drawString(3.0 * inch, height - 2.45 * inch, "Top Predictions")

    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica", 11)
    y = height - 2.8 * inch
    for label, probability in top_predictions:
        pdf.drawString(3.0 * inch, y, f"{label}: {probability:.2%}")
        y -= 0.25 * inch

    pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()
