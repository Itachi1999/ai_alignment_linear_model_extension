from enum import Enum, auto

class ModelType(Enum):
    EPSILON_LP = auto()
    KT_MIN_LP = auto()
    LP3_LOSS = auto()
    LP3_ONE_SIGMOID = auto()
    LP3_TWO_SIGMOID = auto()
    WEIGHTED_KT_MIN_LP = auto()
    BORDA_KT_MIN_LP = auto()
    BTL = auto()
    HINGE = auto()
    BTL_LINEAR = auto()
    LINEAR_HINGE = auto()
    
    @property
    def label(self) -> str:
        return {
            ModelType.EPSILON_LP: r"LP2 ($\theta$ Only)",
            ModelType.KT_MIN_LP: r"LP3 ($\theta$ Only)",
            ModelType.LP3_LOSS: r"LP3 Loss ($\theta$ Only)",
            ModelType.LP3_ONE_SIGMOID: r"LP3 One Sigmoid ($\theta$ Only)",
            ModelType.LP3_TWO_SIGMOID: r"LP3 Two Sigmoid ($\theta$ Only)",
            ModelType.WEIGHTED_KT_MIN_LP: r"Weighted LP3 ($\theta$ Only)",
            ModelType.BORDA_KT_MIN_LP: r"Borda LP3 ($\theta$ Only)",
            ModelType.BTL: "BTL",
            ModelType.HINGE: "Hinge Model",
            ModelType.BTL_LINEAR: "Linear BTL",
            ModelType.LINEAR_HINGE: "Linear Hinge Model",
        }[self]