from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from dataset.dataset_inventory import build_inventory
from dataset.dataset_validator import validate_datasets


def annotation_xml(filename: str, xmax: int = 20) -> str:
    return f"""<annotation><filename>{filename}</filename>
<size><width>20</width><height>10</height><depth>3</depth></size>
<object><name>number_plate</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>{xmax}</xmax><ymax>9</ymax></bndbox>
<attributes><attribute><name>number_plate_text</name><value>TN01AB1234</value></attribute></attributes></object></annotation>"""


class DatasetValidatorTests(unittest.TestCase):
    def test_matches_declared_filename_and_validates_bbox(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            Image.new("RGB", (20, 10)).save(root / "images" / "plate.jpg")
            (root / "annotations" / "plate.xml").write_text(annotation_xml("plate.jpg"), encoding="utf-8")
            inventory = build_inventory(root, ["images", "annotations"])
            result = validate_datasets(root, [{"name": "ocr", "type": "ocr", "images": "images", "annotations": "annotations"}], inventory)
        self.assertEqual(result.relationships[0].match_status, "matched")
        self.assertFalse([issue for issue in result.issues if issue.severity == "error"])

    def test_reports_missing_image_and_out_of_bounds_box(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            (root / "annotations" / "plate.xml").write_text(annotation_xml("missing.jpg", xmax=21), encoding="utf-8")
            inventory = build_inventory(root, ["images", "annotations"])
            result = validate_datasets(root, [{"name": "ocr", "type": "ocr", "images": "images", "annotations": "annotations"}], inventory)
        codes = {issue.code for issue in result.issues}
        self.assertIn("missing_image", codes)
        self.assertIn("bbox_out_of_bounds", codes)

    def test_recognizes_exif_oriented_dimensions(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "images").mkdir()
            (root / "annotations").mkdir()
            image = Image.new("RGB", (20, 10))
            exif = image.getexif()
            exif[274] = 6
            image.save(root / "images" / "plate.jpg", exif=exif)
            xml = annotation_xml("plate.jpg").replace("<width>20</width><height>10</height>", "<width>10</width><height>20</height>")
            (root / "annotations" / "plate.xml").write_text(xml, encoding="utf-8")
            inventory = build_inventory(root, ["images", "annotations"])
            result = validate_datasets(root, [{"name": "ocr", "type": "ocr", "images": "images", "annotations": "annotations"}], inventory)
        codes = {issue.code for issue in result.issues}
        self.assertIn("exif_orientation_required", codes)
        self.assertNotIn("dimension_mismatch", codes)


if __name__ == "__main__":
    unittest.main()
