"""Label ids, names and display colors. The ids must match the pixel values in the masks."""

CLASS_NAMES: tuple[str, ...] = (
    "Background",
    "Eosinophil",
    "Erythroblast",
    "Lymphocyte",
    "Monocyte",
    "Myeloblast",
    "Neutrophil",
    "Basophil",
    "Lymphoblast",
)

# RGB, same palette as the thesis figures.
CLASS_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (128, 0, 128),
    (0, 128, 128),
    (255, 0, 0),
    (0, 165, 255),
)


def class_names(num_classes: int) -> list[str]:
    return [CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"Class {i}" for i in range(num_classes)]
