from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy, MeanSquaredError
from tensorflow.keras.metrics import SparseCategoricalAccuracy, MeanAbsoluteError

# Constants
NUM_SPECIES = 10  # Number of fish species classes
FRESHNESS_SCALE = 10.0  # 0-10 scale

def create_multi_task_model(input_shape=(224, 224, 3)) -> Model:
    """Create a multi-task CNN based on MobileNetV3 for species classification and freshness estimation."""
    base_model = MobileNetV3Small(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = True  # Fine-tune

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.2)(x)

    # Species classification head
    species_output = Dense(NUM_SPECIES, activation='softmax', name='species')(x)

    # Freshness regression head
    freshness_output = Dense(1, activation='linear', name='freshness')(x)

    # Combine outputs
    model = Model(inputs=base_model.input, outputs=[species_output, freshness_output])

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss={'species': SparseCategoricalCrossentropy(), 'freshness': MeanSquaredError()},
        metrics={'species': SparseCategoricalAccuracy(), 'freshness': MeanAbsoluteError()}
    )

    return model

def train_multi_task_model(model: Model, train_data: np.ndarray, train_labels_species: np.ndarray, train_labels_freshness: np.ndarray, epochs: int = 10):
    """Train the multi-task model. Assume train_data is preprocessed images, labels are arrays."""
    model.fit(
        train_data,
        {'species': train_labels_species, 'freshness': train_labels_freshness},
        epochs=epochs,
        validation_split=0.2
    )
    model.save('fish_multi_task_model.h5')