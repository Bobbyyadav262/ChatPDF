"""Generate the sample PDF used by the "Try a sample document" button.

The company and policies are fictional. Run: python scripts/make_sample_pdf.py
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "sample_docs" / "brightwave_employee_handbook.pdf"

PAGES = [
    ("Brightwave Labs Employee Handbook", [
        "Version 3.2, effective 1 March 2026. Brightwave Labs is a fictional 140-person software company "
        "headquartered in Leeds, with a second office in Pune. This handbook explains how we work, what we "
        "offer, and what we expect from each other.",
        "If anything in this handbook conflicts with your employment contract, your contract takes precedence. "
        "Questions about any policy should go to the People Team at people@brightwave.example.",
    ]),
    ("1. Working Hours and Remote Work", [
        "Core collaboration hours are 10:00 to 15:00 in your local office time zone. Outside core hours, you "
        "can arrange your day as you like, as long as you work your contracted 37.5 hours per week.",
        "Brightwave is hybrid. Employees are expected in the office on Tuesdays and Thursdays. You may work "
        "fully remotely for up to 4 weeks per calendar year from another country, with approval from your "
        "manager and the People Team at least 14 days in advance.",
        "Each new employee receives a one-time home office allowance of 600 GBP (or 55,000 INR in Pune), "
        "which can be claimed within the first 90 days of employment.",
    ]),
    ("2. Time Off", [
        "Full-time employees receive 27 days of paid annual leave per year, plus public holidays. After 5 "
        "years of service this increases to 30 days. Part-time employees receive leave pro rata.",
        "Up to 5 unused leave days can be carried over into the next year, and must be used by 31 March. "
        "Leave requests longer than 10 consecutive working days need approval at least 6 weeks in advance.",
        "Sick leave is fully paid for up to 20 working days per year. A doctor's note is required for "
        "absences longer than 5 consecutive working days.",
        "Parental leave: birthing parents receive 26 weeks at full pay; partners receive 8 weeks at full pay. "
        "Both can be taken any time within 12 months of the birth or adoption.",
    ]),
    ("3. Learning and Development", [
        "Every employee has an annual learning budget of 1,500 GBP (or 120,000 INR) for courses, books, "
        "conferences and certifications. Unused budget does not roll over.",
        "Employees also get 5 learning days per year to attend training or work on self-directed study. "
        "Conference travel counts against the learning budget, not the travel budget.",
        "Certifications that are directly relevant to your role, such as AWS or Azure certifications, are "
        "reimbursed in full and do not count against the learning budget, up to two exams per year.",
    ]),
    ("4. Expenses and Travel", [
        "Expenses must be submitted within 30 days through the Expensify app, with a receipt for any item "
        "over 25 GBP. Reimbursements are paid with the next monthly payroll.",
        "Rail travel is standard class for journeys under 3 hours and first class for longer journeys. Flights "
        "under 6 hours are economy; longer flights may be premium economy with director approval.",
        "The daily meal allowance when travelling is 45 GBP in the UK and 3,500 INR in India. Alcohol is not "
        "reimbursable except at approved client events.",
    ]),
    ("5. Security and Equipment", [
        "All laptops must use full-disk encryption and lock automatically after 5 minutes of inactivity. "
        "Lost or stolen equipment must be reported to it-security@brightwave.example within 1 hour.",
        "Multi-factor authentication is mandatory for all company accounts. Customer data must never be "
        "copied to personal devices or personal cloud storage.",
        "Employees may use approved AI coding assistants for company work. Customer confidential data must not "
        "be pasted into any AI tool that is not on the approved tools list maintained by the Security Team.",
        "Equipment is refreshed every 3 years. Employees may buy their old laptop for 100 GBP after a secure "
        "wipe by IT.",
    ]),
]


def main() -> None:
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paragraphs) in enumerate(PAGES):
        story.append(Paragraph(title, styles["Title"] if i == 0 else styles["Heading1"]))
        story.append(Spacer(1, 12))
        for p in paragraphs:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 8))
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    OUT.parent.mkdir(exist_ok=True)
    SimpleDocTemplate(str(OUT), pagesize=A4, title="Brightwave Labs Employee Handbook").build(story)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
