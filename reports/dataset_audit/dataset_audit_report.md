# Dataset Audit Report

## Scope and provenance

- Audited root: `D:\vechicle_data`
- Requested/expected root: `D:/vehicle_data`
- Operation: recursive read-only inspection; source files were not modified.
- Configured source folders: `Annotations`, `Indian_Number_Plates`, `number_plate_annos_ocr`, `number_plate_images_ocr`

## Inventory

- Total files: **95**
- Kinds: annotation=47, image=47, other=1
- Extensions: .ini=1, .jpg=47, .xml=47
- Per source folder: Annotations=27, Indian_Number_Plates=27, number_plate_annos_ocr=20, number_plate_images_ocr=21
- Annotation formats: pascal_voc_xml=47

### Verified directory structure

```text
vechicle_data/
|-- Annotations/Annotations/                         # 27 XML files
|-- Indian_Number_Plates/Sample_Images/              # 27 JPEG files
|-- number_plate_annos_ocr/number_plate_annos_ocr/   # 20 XML files
`-- number_plate_images_ocr/number_plate_images_ocr/ # 20 JPEG + desktop.ini
```

## Verified dataset mappings

| Dataset | Images | Annotations | Objects | OCR labels |
|---|---:|---:|---:|---:|
| plate_detection | 27 | 27 | 27 | 0 |
| plate_detection_with_ocr | 20 | 20 | 25 | 25 |

Mappings are accepted only when the XML `<filename>` matches an image basename in the configured image folder. See `dataset_relationships.csv` for file-level evidence.

## Classes and OCR labels

- Detection object classes: `number_plate` (52)
- Unique OCR text labels: **24** across **25** annotated objects.
- OCR values are preserved exactly as found in XML; no normalization or corrections were applied.

## Data quality findings

- Corrupt/unreadable images: **0**
- Duplicate-content groups: **0**
- Annotation/image pairs requiring EXIF orientation before box use: **13**
- Total validation issues: **14**

| Severity | Code | Count |
|---|---|---:|
| warning | `exif_orientation_required` | 13 |
| warning | `ocr_format_suspect` | 1 |

## Format conclusion

Both configured annotation groups are Pascal VOC-style XML with floating-point bounding boxes and a custom `<attributes>` block. The OCR group stores `number_plate_text` per object; the detection group does not. These are not YOLO, COCO, JSON, or plain-text labels.

## Recommended mapping

- Plate detection: pair `Indian_Number_Plates/Sample_Images` with `Annotations/Annotations` by each XML `<filename>` value.
- Detection plus OCR ground truth: pair `number_plate_images_ocr/number_plate_images_ocr` with `number_plate_annos_ocr/number_plate_annos_ocr`; use every object box and its exact `number_plate_text` attribute.
- Do not treat the OCR images as already-cropped single-plate images: an image can contain multiple annotated plates.
- Before splitting, establish vehicle/session grouping metadata where possible; filenames alone do not prove independence.

## Preparation gate

No conversion, splitting, copying, or model training was performed. After approval, Phase 2 should create the external raw/processed separation without changing these sources. Phase 3 can then convert validated boxes to YOLO as a derived artifact and create group-aware train/validation/test manifests.

## Generated evidence

- `dataset_inventory.csv`: every discovered file, hash, format, dimensions, and integrity result.
- `dataset_relationships.csv`: XML-to-image matches, object counts, classes, and preserved OCR text.
- `dataset_issues.csv`: machine-readable validation issues.
- `audit_summary.json`: aggregate counts for automation.
