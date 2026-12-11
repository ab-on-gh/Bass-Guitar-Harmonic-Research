import numpy as np 
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import ConfusionMatrixDisplay

# DATA PROCESSING, create TRAINING and TESTING datasets
df = pd.read_csv("~/research/dataset.csv")
harmonics = ["h2", "h3", "h4", "h5", "h6", "h7", "h8", "h9", "h10"]

clean_df = df.dropna(subset=["technique", "string (note)", "f0", *harmonics]).reset_index(drop=True)
technique_names = sorted(clean_df["technique"].unique())

lbl_to_id = {name: i for i, name in enumerate(technique_names)}
id_to_lbl = {i: name for name, i in lbl_to_id.items()}

string_dummies = pd.get_dummies(clean_df["string (note)"], prefix="string", dtype=np.float32) # one-hot encode the string
features_df = pd.concat([clean_df[harmonics], clean_df[["f0"]], string_dummies], axis=1)

y = clean_df["technique"].map(lbl_to_id).to_numpy()
x = features_df.to_numpy()

training_indices = features_df.sample(frac=0.75, random_state=3).index
testing_indices = features_df.drop(training_indices).index

x_train, y_train = x[training_indices], y[training_indices]
x_test, y_test = x[testing_indices], y[testing_indices]

# BUILDING & TRAINING
model = tf.keras.Sequential([
    tf.keras.Input((x_train.shape[1],)),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(len(technique_names), activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics = ['accuracy'])

epochs = 50
batch_size = 5
model.fit(
    x_train, y_train, 
    epochs = epochs,
    batch_size = batch_size
    )

# TESTING
loss, accuracy = model.evaluate(x_test, y_test)
y_pred = tf.argmax(model.predict(x_test), axis=1)

confusion_matrix = tf.math.confusion_matrix(
    labels=y_test,
    predictions=y_pred,
    num_classes=len(technique_names)
)

# SAVING INFO & GRAPHS
confusion_matrix_df = pd.DataFrame(confusion_matrix, index=technique_names, columns=technique_names)
metrics = {
    "confusion matrix": confusion_matrix,
    "confusion dataframe": confusion_matrix_df,
    "tested loss": loss,
    "tested accuracy": accuracy,
    "test size": len(x_test),
    "train size": len(x_train),
    "epochs": epochs,
    "batch_size": batch_size
    }

print(f"Test loss: {loss}, test accuracy: {accuracy}")

disp = ConfusionMatrixDisplay(
    confusion_matrix=confusion_matrix_df.to_numpy(),
    display_labels=confusion_matrix_df.index,
)
print(confusion_matrix)
disp.plot(xticks_rotation=45)
plt.show()

input("Save?")
pickle.dump(metrics, open('metrics.pkl', 'wb'))
disp.plot(xticks_rotation=45)
plt.savefig("confusion_matrix.png")