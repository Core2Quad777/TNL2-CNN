from keras.models import load_model

model = load_model('../trained_models/gender_models/gender_mini_XCEPTION.21-0.95.hdf5', compile=False)

for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.output_shape)
