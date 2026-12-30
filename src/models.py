# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, LSTM, Dropout, Conv1D, MaxPooling1D, GlobalMaxPooling1D, Embedding
# from transformers import TFAutoModel, AutoTokenizer

# # 1. LSTM Model
# def build_lstm_model(input_dim, output_dim, lstm_units=64, dropout_rate=0.5):
#     """
#     Build an LSTM-based model for text classification.
#     Args:
#         input_dim (int): Number of input features (e.g., TF-IDF vector length).
#         output_dim (int): Number of classes (e.g., 4 for AG News).
#         lstm_units (int): Number of LSTM units.
#         dropout_rate (float): Dropout rate for regularization.
#     """
#     model = Sequential([
#         tf.keras.layers.Reshape((1, input_dim), input_shape=(input_dim,)),
#         LSTM(lstm_units, return_sequences=False),
#         Dropout(dropout_rate),
#         Dense(32, activation='relu'),
#         Dropout(dropout_rate),
#         Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# # 2. CNN Model
# def build_cnn_model(input_dim, output_dim, filters=64, kernel_size=3, dropout_rate=0.5):
#     """
#     Build a CNN-based model for text classification.
#     Args:
#         input_dim (int): Number of input features (e.g., TF-IDF vector length).
#         output_dim (int): Number of classes.
#         filters (int): Number of filters in Conv1D layer.
#         kernel_size (int): Size of the convolution window.
#         dropout_rate (float): Dropout rate.
#     """
#     model = Sequential([
#         tf.keras.layers.Reshape((input_dim, 1), input_shape=(input_dim,)),
#         Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', padding='valid'),
#         MaxPooling1D(pool_size=2),
#         Conv1D(filters=filters // 2, kernel_size=kernel_size, activation='relu', padding='valid'),
#         GlobalMaxPooling1D(),
#         Dropout(dropout_rate),
#         Dense(32, activation='relu'),
#         Dropout(dropout_rate),
#         Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# # 3. BERT Model
# def build_bert_model(model_name='bert-base-uncased', output_dim=4, max_length=128, trainable=True, learning_rate=2e-5):
#     """
#     Build a BERT-based model for text classification.
#     Args:
#         model_name (str): Pretrained BERT model name from Hugging Face.
#         output_dim (int): Number of classes.
#         max_length (int): Maximum sequence length for tokenization.
#         trainable (bool): Whether to fine-tune BERT layers.
#     """
#     # Load BERT backbone
#     bert = TFAutoModel.from_pretrained(model_name)
#     bert.trainable = trainable  # Freeze or fine-tune BERT

#     # Define input layers
#     input_ids = tf.keras.layers.Input(shape=(max_length,), dtype=tf.int32, name='input_ids')
#     attention_mask = tf.keras.layers.Input(shape=(max_length,), dtype=tf.int32, name='attention_mask')

#     # Get BERT outputs
#     bert_output = bert(input_ids, attention_mask=attention_mask)[0]  # [batch_size, max_length, hidden_size]
#     cls_token = bert_output[:, 0, :]  # Take [CLS] token for classification

#     # Add classification head
#     x = Dropout(0.3)(cls_token)
#     x = Dense(128, activation='relu')(x)
#     x = Dropout(0.3)(x)
#     output = Dense(output_dim, activation='softmax')(x)

#     # Build and compile model
#     model = tf.keras.Model(inputs=[input_ids, attention_mask], outputs=output)
#     model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'])
#     return model

# if __name__ == "__main__":
#     # Test model builds (optional)
#     lstm = build_lstm_model(input_dim=5000, output_dim=4)
#     cnn = build_cnn_model(input_dim=5000, output_dim=4)
#     bert = build_bert_model()
#     print("LSTM Summary:")
#     lstm.summary()
#     print("\nCNN Summary:")
#     cnn.summary()
#     print("\nBERT Summary:")
#     bert.summary()

#v2

# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, LSTM, Dropout, Conv1D, MaxPooling1D, GlobalMaxPooling1D, Embedding
# from transformers import TFAutoModel

# # 1. LSTM Model (unchanged)
# def build_lstm_model(input_dim, output_dim, lstm_units=64, dropout_rate=0.5):
#     model = Sequential([
#         tf.keras.layers.Reshape((1, input_dim), input_shape=(input_dim,)),
#         LSTM(lstm_units, return_sequences=False),
#         Dropout(dropout_rate),
#         Dense(32, activation='relu'),
#         Dropout(dropout_rate),
#         Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# # 2. CNN Model (unchanged)
# def build_cnn_model(input_dim, output_dim, filters=64, kernel_size=3, dropout_rate=0.5):
#     model = Sequential([
#         tf.keras.layers.Reshape((input_dim, 1), input_shape=(input_dim,)),
#         Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', padding='valid'),
#         MaxPooling1D(pool_size=2),
#         Conv1D(filters=filters // 2, kernel_size=kernel_size, activation='relu', padding='valid'),
#         GlobalMaxPooling1D(),
#         Dropout(dropout_rate),
#         Dense(32, activation='relu'),
#         Dropout(dropout_rate),
#         Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# # 3. BERT Model (updated)
# def build_bert_model(model_name='bert-base-uncased', output_dim=4, max_length=128, trainable=True):
#     """
#     Build a BERT-based model for text classification.
#     Args:
#         model_name (str): Pretrained BERT model name.
#         output_dim (int): Number of classes.
#         max_length (int): Maximum sequence length (for reference, not used in model definition).
#         trainable (bool): Whether to fine-tune BERT layers.
#     """
#     # Load BERT backbone
#     bert = TFAutoModel.from_pretrained(model_name)
#     bert.trainable = trainable  # Freeze or fine-tune BERT

#     # Define a custom Keras model
#     class BertClassifier(tf.keras.Model):
#         def __init__(self, bert, output_dim):
#             super(BertClassifier, self).__init__()
#             self.bert = bert
#             self.dropout = Dropout(0.3)
#             self.dense1 = Dense(128, activation='relu')
#             self.dropout2 = Dropout(0.3)
#             self.dense2 = Dense(output_dim, activation='softmax')

#         def call(self, inputs, training=False):
#             input_ids = inputs['input_ids']
#             attention_mask = inputs['attention_mask']
#             bert_output = self.bert(input_ids, attention_mask=attention_mask)[0]  # [batch_size, max_length, hidden_size]
#             cls_token = bert_output[:, 0, :]  # Take [CLS] token
#             x = self.dropout(cls_token, training=training)
#             x = self.dense1(x)
#             x = self.dropout2(x, training=training)
#             return self.dense2(x)

#     # Instantiate and compile
#     model = BertClassifier(bert, output_dim)
#     model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
#                   loss='categorical_crossentropy',
#                   metrics=['accuracy'])
#     return model

# if __name__ == "__main__":
#     lstm = build_lstm_model(input_dim=5000, output_dim=4)
#     cnn = build_cnn_model(input_dim=5000, output_dim=4)
#     bert = build_bert_model()
#     print("LSTM Summary:")
#     lstm.summary()
#     print("\nCNN Summary:")
#     cnn.summary()
#     # Note: BERT summary won't work without building with inputs


# v3

import json
import tempfile
import zipfile

import tensorflow as tf
import tf_keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Conv1D, MaxPooling1D, GlobalMaxPooling1D
from transformers import BertConfig, TFBertModel

# 1. LSTM Model (Fixed Reshaping for TF-IDF)
def build_lstm_model(input_dim, output_dim, lstm_units=64, dropout_rate=0.5):
    model = Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Reshape((1, input_dim)),
        LSTM(lstm_units, return_sequences=False),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(output_dim, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 2. CNN Model (Adjusted Parameters)
def build_cnn_model(input_dim, output_dim, filters=32, kernel_size=5, dropout_rate=0.5):
    # Check if input_dim is large enough for convolution and pooling
    min_input_dim = kernel_size + 2  # Minimum size to avoid issues after conv and pooling
    if input_dim < min_input_dim:
        raise ValueError(f"input_dim ({input_dim}) must be at least {min_input_dim} for the given kernel_size and pooling settings.")
    model = Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Reshape((input_dim, 1)),
        Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=filters // 2, kernel_size=kernel_size, activation='relu', padding='same'),
        GlobalMaxPooling1D(),
        Dropout(dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(output_dim, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# 3. BERT Classifier
# TFBertModel is a tf_keras (Keras 2) model. It must sit inside a tf_keras model too: a Keras 3
# (tf.keras) model does not track its weights, so they would be neither trained nor saved.
@tf_keras.utils.register_keras_serializable(package='HybridSwarm')
class BertClassifier(tf_keras.Model):
    def __init__(self, model_name='bert-base-uncased', output_dim=4, trainable=True, bert_config=None, **kwargs):
        super().__init__(**kwargs)
        self.output_dim = output_dim
        self.bert_trainable = trainable
        if bert_config is None:
            self.bert = TFBertModel.from_pretrained(model_name)
        else:  # Loading a saved model: only the architecture is needed, the weights come from the file
            self.bert = TFBertModel(BertConfig.from_dict(bert_config))
        self.bert.trainable = trainable  # Freezes only BERT; the layers below always train
        self.dropout1 = tf_keras.layers.Dropout(0.2)
        self.dense1 = tf_keras.layers.Dense(128, activation='relu')
        self.dropout2 = tf_keras.layers.Dropout(0.2)
        self.dense2 = tf_keras.layers.Dense(output_dim, activation='softmax')

    def call(self, inputs, training=False):
        bert_output = self.bert(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'],
                                training=training)[1]  # Pooler output
        x = self.dropout1(bert_output, training=training)
        x = self.dense1(x)
        x = self.dropout2(x, training=training)
        return self.dense2(x)

    def get_config(self):
        return {
            'name': self.name,
            'output_dim': self.output_dim,
            'trainable': self.bert_trainable,
            'bert_config': self.bert.config.to_dict()
        }

    def build_from_config(self, config):
        # Create the weights before they are loaded. The default uses float inputs, but token ids must be ints.
        dummy = tf.ones((1, 8), dtype=tf.int32)
        self({'input_ids': dummy, 'attention_mask': dummy})

    @classmethod
    def from_config(cls, config, custom_objects=None):
        return cls(**config)

# 4. BERT Model
def build_bert_model(model_name='bert-base-uncased', output_dim=4, max_length=128, trainable=True, learning_rate=None):
    # max_length is set when tokenizing; it is accepted here only so existing callers keep working
    if learning_rate is None:
        learning_rate = 2e-5 if trainable else 1e-3  # Higher LR if BERT is frozen
    model = BertClassifier(model_name=model_name, output_dim=output_dim, trainable=trainable)
    model.compile(optimizer=tf_keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def load_bert_model(path):
    """Load a BERT model saved with model.save(path), ready for prediction (compile it to train further).

    tf.keras.models.load_model cannot read it, and tf_keras takes minutes because it reads the large
    weights file from inside the zip. Extracting the weights first takes seconds.
    """
    with zipfile.ZipFile(path) as z:
        config = json.loads(z.read('config.json')).get('config', {})
        if 'bert_config' not in config:
            raise ValueError(f"{path} was saved by an older version that did not store the BERT weights. "
                             "Retrain it with notebooks/02_baseline_models.ipynb.")
        model = BertClassifier.from_config(config)
        model.build_from_config({})
        with tempfile.TemporaryDirectory() as tmp:
            model.load_weights(z.extract('model.weights.h5', tmp))
    return model

if __name__ == "__main__":
    # Test model builds with updated input_dim
    input_dim = 2000  # Updated to match reduced features
    lstm = build_lstm_model(input_dim=input_dim, output_dim=4)
    cnn = build_cnn_model(input_dim=input_dim, output_dim=4)
    
    # Build BERT model with dummy inputs to print summary
    bert = build_bert_model()
    max_length = 128
    dummy_input = {
        'input_ids': tf.zeros((1, max_length), dtype=tf.int32),
        'attention_mask': tf.ones((1, max_length), dtype=tf.int32)
    }
    bert(dummy_input)  # Call the model to initialize weights

    print("LSTM Summary:")
    lstm.summary()
    print("\nCNN Summary:")
    cnn.summary()
    print("\nBERT Summary:")
    bert.summary()
    
#v4

# import tensorflow as tf
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Dense, LSTM, Dropout, Conv1D, MaxPooling1D, GlobalMaxPooling1D
# from transformers import TFAutoModel
# from transformers import TFBertModel

# class BertClassifier(tf.keras.Model):
#     def __init__(self, trainable=True, learning_rate=2e-5, **kwargs):
#         super(BertClassifier, self).__init__(**kwargs)
#         self.bert = TFBertModel.from_pretrained('bert-base-uncased', trainable=trainable)
#         self.dropout = tf.keras.layers.Dropout(0.1)
#         self.classifier = tf.keras.layers.Dense(4, activation='softmax')
#         self.learning_rate = learning_rate
#         self.trainable = trainable  # Store trainable as an attribute
        
#         # Compile the model during initialization
#         self.compile(
#             optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
#             loss='categorical_crossentropy',
#             metrics=['accuracy']
#         )

#     def call(self, inputs, training=False):
#         input_ids = inputs['input_ids']
#         attention_mask = inputs['attention_mask']
#         bert_output = self.bert(input_ids, attention_mask=attention_mask, training=training)
#         pooled_output = bert_output[1]  # Use [CLS] token output
#         dropped = self.dropout(pooled_output, training=training)
#         return self.classifier(dropped)

#     def get_config(self):
#         config = super(BertClassifier, self).get_config()
#         config.update({
#             'trainable': self.trainable,
#             'learning_rate': self.learning_rate
#         })
#         return config

#     @classmethod
#     def from_config(cls, config):
#         return cls(**config)

# def build_lstm_model(input_dim, output_dim, lstm_units=64, dropout_rate=0.2):
#     model = tf.keras.Sequential([
#         tf.keras.layers.Input(shape=(input_dim,)),
#         tf.keras.layers.Reshape((input_dim, 1)),
#         tf.keras.layers.LSTM(lstm_units),
#         tf.keras.layers.Dropout(dropout_rate),
#         tf.keras.layers.Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# def build_cnn_model(input_dim, output_dim, filters=64, kernel_size=3):
#     model = tf.keras.Sequential([
#         tf.keras.layers.Input(shape=(input_dim,)),
#         tf.keras.layers.Reshape((input_dim, 1)),
#         tf.keras.layers.Conv1D(filters, kernel_size, activation='relu'),
#         tf.keras.layers.GlobalMaxPooling1D(),
#         tf.keras.layers.Dense(output_dim, activation='softmax')
#     ])
#     model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
#     return model

# def build_bert_model(trainable=True, learning_rate=2e-5):
#     return BertClassifier(trainable=trainable, learning_rate=learning_rate)


