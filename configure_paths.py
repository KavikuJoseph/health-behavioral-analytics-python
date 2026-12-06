
from pathlib import Path
import re

# Locate portfolio root
root = Path(__file__).resolve().parent

scripts = root / "scripts"

# Dataset filenames
datasets = {
    "vitals-log-2026-11-30.csv",
    "cleaned_health_data.csv"
}

updates = {}

for file in sorted(scripts.glob("*.py")):

    code = file.read_text(encoding="utf-8-sig")
    original = code

    # Update project root
    code = code.replace(
        "Path(__file__).resolve().parent",
        "Path(__file__).resolve().parent.parent"
    )

    # Redirect file paths to correct folders
    def redirect(match):
        quote = match.group(1)
        filename = match.group(2)

        if filename in datasets:
            destination = "data"

        elif filename.endswith(".png"):
            destination = "visualizations"

        elif filename.endswith((".csv", ".txt")):
            destination = "reports"

        else:
            return match.group(0)

        return (
            f'folder / "{destination}" / '
            f'{quote}{filename}{quote}'
        )

    code = re.sub(
        r'folder\s*/\s*(["\'])([^"\']+)\1',
        redirect,
        code
    )

    # Handle dynamically named grid search reports
    code = code.replace(
        'folder / f"',
        'folder / "reports" / f"'
    )

    # Handle the original data cleaning script
    if file.name == "analysis.py":

        if "from pathlib import Path" not in code:
            code = (
                "from pathlib import Path\n"
                "folder = Path(__file__).resolve().parent.parent\n"
                + code
            )

        for filename in datasets:
            code = re.sub(
                r'(?<!/ )(["\'])'
                + re.escape(filename)
                + r'\1',
                f'folder / "data" / "{filename}"',
                code
            )

    # Check Python syntax before saving
    compile(code, str(file), "exec")

    if code != original:
        updates[file] = code

# Save updated portfolio scripts
for file, code in updates.items():
    file.write_text(code, encoding="utf-8")
    print(f"UPDATED: {file.name}")

print("\nCONFIGURATION COMPLETED")
print(f"Scripts updated: {len(updates)}")
print("Original project files remain unchanged.")
