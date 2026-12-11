from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dataset.annotation_parser import AnnotationParseError, parse_pascal_voc


VALID_XML = """<annotation>
<folder>sample</folder><filename>plate.jpg</filename>
<size><width>100</width><height>80</height><depth>3</depth></size>
<object><name>number_plate</name><bndbox>
<xmin>10.5</xmin><ymin>20</ymin><xmax>70.25</xmax><ymax>60</ymax>
</bndbox><attributes><attribute><name>number_plate_text</name><value>TN38AB1234</value></attribute></attributes></object>
</annotation>"""


class AnnotationParserTests(unittest.TestCase):
    def test_parses_float_boxes_and_ocr_attribute(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "plate.xml"
            path.write_text(VALID_XML, encoding="utf-8")
            annotation = parse_pascal_voc(path)
        self.assertEqual(annotation.filename, "plate.jpg")
        self.assertEqual(annotation.objects[0].bbox.xmin, 10.5)
        self.assertEqual(annotation.objects[0].attributes["number_plate_text"], "TN38AB1234")

    def test_rejects_missing_size(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "bad.xml"
            path.write_text("<annotation><filename>x.jpg</filename></annotation>", encoding="utf-8")
            with self.assertRaises(AnnotationParseError):
                parse_pascal_voc(path)


if __name__ == "__main__":
    unittest.main()
