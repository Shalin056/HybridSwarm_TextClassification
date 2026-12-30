import numpy as np
import tensorflow as tf
from models import build_lstm_model, build_cnn_model, build_bert_model
import gc

# Every swarm optimizer accepts custom_eval: a function that takes a position and returns a score to
# maximize. When given, it replaces the default scoring (e.g. for feature selection).
# ACO needs scores >= 0, because it adds them to its pheromone.

class PSO:
    def __init__(self, n_particles, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_particles = n_particles
        self.bounds = bounds
        self.n_dims = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        self.positions = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (n_particles, self.n_dims))
        self.velocities = np.zeros((n_particles, self.n_dims))
        self.pbest_positions = self.positions.copy()
        self.pbest_scores = np.full(n_particles, -np.inf)
        self.gbest_position = self.positions[0].copy()
        self.gbest_score = -np.inf
        self.gbest_scores_history = []
        self.gbest_positions_history = []
        self.avg_velocity_history = []
        self.avg_distance_to_gbest_history = []
        self.diversity_history = []

    # Inside the GridSearch class
    def evaluate(self, position):
        if self.custom_eval is not None:
            return self.custom_eval(position)
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, 
                                     lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), callbacks=[early_stopping], verbose=0)
            val_loss, val_acc = model.evaluate(self.X_val, self.y_val, verbose=0)
        return val_acc

    def optimize(self, max_iter, w=0.9, c1=2.5, c2=1.5):
        for _ in range(max_iter):
            for i in range(self.n_particles):
                score = self.evaluate(self.positions[i])
                if score > self.pbest_scores[i]:
                    self.pbest_scores[i] = score
                    self.pbest_positions[i] = self.positions[i].copy()
                if score > self.gbest_score:
                    self.gbest_score = score
                    self.gbest_position = self.positions[i].copy()
            
            self.gbest_scores_history.append(self.gbest_score)
            self.gbest_positions_history.append(self.gbest_position.copy())
            avg_velocity = np.mean(np.linalg.norm(self.velocities, axis=1))
            self.avg_velocity_history.append(avg_velocity)
            distances = np.linalg.norm(self.positions - self.gbest_position, axis=1)
            avg_distance = np.mean(distances)
            self.avg_distance_to_gbest_history.append(avg_distance)
            diversity = np.std(self.positions, axis=0).mean()
            self.diversity_history.append(diversity)
            
            r1, r2 = np.random.rand(2)
            self.velocities = (w * self.velocities + 
                               c1 * r1 * (self.pbest_positions - self.positions) + 
                               c2 * r2 * (self.gbest_position - self.positions))
            self.positions = self.positions + self.velocities
            for d in range(self.n_dims):
                self.positions[:, d] = np.clip(self.positions[:, d], self.bounds[d][0], self.bounds[d][1])
        
        return self.gbest_position, self.gbest_score

class GWO:
    def __init__(self, n_wolves, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_wolves = n_wolves
        self.bounds = bounds
        self.n_dims = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        self.positions = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (n_wolves, self.n_dims))
        self.alpha_pos = self.positions[0].copy()
        self.beta_pos = self.positions[0].copy()
        self.delta_pos = self.positions[0].copy()
        self.alpha_score = -np.inf
        self.beta_score = -np.inf
        self.delta_score = -np.inf
        self.alpha_scores_history = []
        self.alpha_positions_history = []
        self.avg_distance_to_alpha_history = []
        self.diversity_history = []

    def evaluate(self, position):
        if self.custom_eval is not None:
            return self.custom_eval(position)
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, 
                                     lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), 
                      validation_data=(self.X_val, self.y_val), callbacks=[early_stopping], verbose=0)
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self, max_iter):
        for t in range(max_iter):
            a = 2 - 2 * t / max_iter
            for i in range(self.n_wolves):
                score = self.evaluate(self.positions[i])
                if score > self.alpha_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = self.beta_pos.copy()
                    self.beta_score = self.alpha_score
                    self.beta_pos = self.alpha_pos.copy()
                    self.alpha_score = score
                    self.alpha_pos = self.positions[i].copy()
                elif score > self.beta_score:
                    self.delta_score = self.beta_score
                    self.delta_pos = self.beta_pos.copy()
                    self.beta_score = score
                    self.beta_pos = self.positions[i].copy()
                elif score > self.delta_score:
                    self.delta_score = score
                    self.delta_pos = self.positions[i].copy()
            
            self.alpha_scores_history.append(self.alpha_score)
            self.alpha_positions_history.append(self.alpha_pos.copy())
            distances = np.linalg.norm(self.positions - self.alpha_pos, axis=1)
            avg_distance = np.mean(distances)
            self.avg_distance_to_alpha_history.append(avg_distance)
            diversity = np.std(self.positions, axis=0).mean()
            self.diversity_history.append(diversity)
            
            for i in range(self.n_wolves):
                for d in range(self.n_dims):
                    r1, r2 = np.random.rand(2)
                    A1 = 2 * a * r1 - a
                    C1 = 2 * r2
                    D_alpha = abs(C1 * self.alpha_pos[d] - self.positions[i, d])
                    X1 = self.alpha_pos[d] - A1 * D_alpha
                    
                    r1, r2 = np.random.rand(2)
                    A2 = 2 * a * r1 - a
                    C2 = 2 * r2
                    D_beta = abs(C2 * self.beta_pos[d] - self.positions[i, d])
                    X2 = self.beta_pos[d] - A2 * D_beta
                    
                    r1, r2 = np.random.rand(2)
                    A3 = 2 * a * r1 - a
                    C3 = 2 * r2
                    D_delta = abs(C3 * self.delta_pos[d] - self.positions[i, d])
                    X3 = self.delta_pos[d] - A3 * D_delta
                    
                    self.positions[i, d] = (X1 + X2 + X3) / 3
                self.positions[i] = np.clip(self.positions[i], [b[0] for b in self.bounds], [b[1] for b in self.bounds])
        
        return self.alpha_pos, self.alpha_score

class HybridPSOGWO:
    def __init__(self, n_agents, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_agents = n_agents
        self.bounds = bounds
        self.n_dims = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        self.pso_positions = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (n_agents, self.n_dims))
        self.best_position = None
        self.best_score = -np.inf
        self.best_scores_history = []
        self.best_positions_history = []
        self.avg_velocity_history = []
        self.avg_distance_to_best_history = []
        self.diversity_history = []

    def optimize(self, max_iter):
        half_iter = max_iter // 2
        # PSO Phase
        pso = PSO(self.n_agents, self.bounds, self.model_type, self.input_dim, self.output_dim, 
                  self.X_train, self.y_train, self.X_val, self.y_val, custom_eval=self.custom_eval)
        pso.positions = self.pso_positions.copy()
        pso_best_pos, pso_best_score = pso.optimize(half_iter)
        self.best_scores_history.extend(pso.gbest_scores_history)
        self.best_positions_history.extend(pso.gbest_positions_history)
        self.avg_velocity_history.extend(pso.avg_velocity_history)
        self.avg_distance_to_best_history.extend(pso.avg_distance_to_gbest_history)
        self.diversity_history.extend(pso.diversity_history)
        self.best_position = pso_best_pos.copy()
        self.best_score = pso_best_score

        # GWO Phase with initial positions from PSO
        gwo = GWO(self.n_agents, self.bounds, self.model_type, self.input_dim, self.output_dim, 
                  self.X_train, self.y_train, self.X_val, self.y_val, custom_eval=self.custom_eval)
        gwo.positions = pso.positions.copy()
        gwo_best_pos, gwo_best_score = gwo.optimize(max_iter - half_iter)
        self.best_scores_history.extend(gwo.alpha_scores_history)
        self.best_positions_history.extend(gwo.alpha_positions_history)
        self.avg_distance_to_best_history.extend(gwo.avg_distance_to_alpha_history)
        self.avg_velocity_history.extend([0] * (max_iter - half_iter))
        self.diversity_history.extend(gwo.diversity_history)

        if gwo_best_score > self.best_score:
            self.best_position = gwo_best_pos
            self.best_score = gwo_best_score
        
        return self.best_position, self.best_score

class HybridPSOFA:
    def __init__(self, n_agents, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_agents = n_agents
        self.bounds = bounds
        self.n_dims = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        
        self.positions = np.random.uniform([b[0] for b in bounds], [b[1] for b in bounds], (n_agents, self.n_dims))
        self.velocities = np.zeros((n_agents, self.n_dims))
        self.pbest_positions = self.positions.copy()
        self.pbest_scores = np.full(n_agents, -np.inf)
        self.gbest_position = self.positions[0].copy()
        self.gbest_score = -np.inf
        self.best_scores_history = []
        self.best_positions_history = []
        self.alpha = 0.5  # FA randomness factor
        self.beta0 = 1.0  # FA attraction coefficient
        self.gamma = 1.0  # FA light absorption coefficient
        self.w = 0.9      # PSO inertia weight
        self.c1 = 2.5     # PSO cognitive coefficient
        self.c2 = 1.5     # PSO social coefficient

    def evaluate(self, position):
        if self.custom_eval is not None:
            return self.custom_eval(position)
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, 
                                     lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), 
                      validation_data=(self.X_val, self.y_val), callbacks=[early_stopping], verbose=0)
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self, max_iter):
        for t in range(max_iter):
            scores = np.zeros(self.n_agents)
            # Evaluate all agents
            for i in range(self.n_agents):
                score = self.evaluate(self.positions[i])
                scores[i] = score
                if score > self.pbest_scores[i]:
                    self.pbest_scores[i] = score
                    self.pbest_positions[i] = self.positions[i].copy()
                if score > self.gbest_score:
                    self.gbest_score = score
                    self.gbest_position = self.positions[i].copy()

            self.best_scores_history.append(self.gbest_score)
            self.best_positions_history.append(self.gbest_position.copy())

            # PSO Update (Global Exploration)
            r1, r2 = np.random.rand(2)
            self.velocities = (self.w * self.velocities + 
                               self.c1 * r1 * (self.pbest_positions - self.positions) + 
                               self.c2 * r2 * (self.gbest_position - self.positions))
            self.positions = self.positions + self.velocities

            # Firefly Attraction (Local Exploitation)
            for i in range(self.n_agents):
                for j in range(self.n_agents):
                    if scores[j] > scores[i]:
                        r = np.sum((self.positions[i] - self.positions[j]) ** 2)
                        beta = self.beta0 * np.exp(-self.gamma * r)
                        self.positions[i] += beta * (self.positions[j] - self.positions[i]) + \
                                             self.alpha * (np.random.uniform(-0.5, 0.5, self.n_dims))

            # Clip positions to bounds
            for d in range(self.n_dims):
                self.positions[:, d] = np.clip(self.positions[:, d], self.bounds[d][0], self.bounds[d][1])
        
        return self.gbest_position, self.gbest_score

class GridSearch:
    def __init__(self, param_grid, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val):
        self.param_grid = param_grid
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_params = None
        self.best_score = -np.inf
        self.scores_history = []

    def evaluate(self, params):
        tf.keras.backend.clear_session()
        gc.collect()
    
        # Build the model based on model_type
        if self.model_type == 'lstm':
            model = build_lstm_model(
                input_dim=self.input_dim,
                output_dim=self.output_dim,
                lstm_units=int(params['lstm_units']),
                dropout_rate=params['dropout_rate']
            )
            batch_size = int(params['batch_size'])
            # Train the model
            model.fit(
                self.X_train, self.y_train,
                epochs=5,  # Fixed number of epochs for hyperparameter search
                batch_size=batch_size,
                verbose=0
            )
            # Evaluate on validation data
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]  # [1] is accuracy
    
        elif self.model_type == 'cnn':
            model = build_cnn_model(
                input_dim=self.input_dim,
                output_dim=self.output_dim,
                filters=int(params['filters']),
                kernel_size=int(params['kernel_size']),
                dropout_rate=params['dropout_rate']
            )
            batch_size = int(params['batch_size'])
            # Train the model
            model.fit(
                self.X_train, self.y_train,
                epochs=5,
                batch_size=batch_size,
                verbose=0
            )
            # Evaluate on validation data
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]  # [1] is accuracy
    
        elif self.model_type == 'bert':
            model = build_bert_model(
                max_length=self.input_dim,  # max_length for BERT
                output_dim=self.output_dim,
                learning_rate=params['learning_rate']
            )
            batch_size = int(params['batch_size'])
            # Train the model (BERT expects inputs as a dictionary)
            model.fit(
                {'input_ids': self.X_train['input_ids'], 'attention_mask': self.X_train['attention_mask']},
                self.y_train,
                epochs=3,  # Fewer epochs for BERT due to computational cost
                batch_size=batch_size,
                verbose=0
            )
            # Evaluate on validation data
            score = model.evaluate(
                {'input_ids': self.X_val['input_ids'], 'attention_mask': self.X_val['attention_mask']},
                self.y_val,
                verbose=0
            )[1]  # [1] is accuracy
    
        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")
    
        return score

    def optimize(self):
        import itertools
        param_combinations = list(itertools.product(*self.param_grid.values()))
        for combo in param_combinations:
            params = dict(zip(self.param_grid.keys(), combo))
            score = self.evaluate(params)
            self.scores_history.append(score)
            if score > self.best_score:
                self.best_score = score
                self.best_params = params
        return self.best_params, self.best_score

class RandomSearch:
    def __init__(self, n_iter, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val):
        self.n_iter = n_iter
        self.bounds = bounds
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.best_position = None
        self.best_score = -np.inf
        self.scores_history = []

    def evaluate(self, position):
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, 
                                     lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), 
                      validation_data=(self.X_val, self.y_val), callbacks=[early_stopping], verbose=0)
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self):
        for _ in range(self.n_iter):
            position = np.array([np.random.uniform(low, high) for low, high in self.bounds])
            score = self.evaluate(position)
            self.scores_history.append(score)
            if score > self.best_score:
                self.best_score = score
                self.best_position = position
        return self.best_position, self.best_score

class ACO:
    def __init__(self, n_ants, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_ants = n_ants
        self.bounds = bounds
        self.n_params = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.pheromone = np.ones((self.n_params, 100))
        self.pheromone *= 1.0
        self.tau = 0.1
        self.alpha = 1.0
        self.beta = 2.0
        self.best_scores_history = []
        self.best_positions_history = []

    def _discretize_params(self, params):
        indices = []
        for i, (low, high) in enumerate(self.bounds):
            value = params[i]
            idx = int(((value - low) / (high - low)) * 99)
            idx = min(max(idx, 0), 99)
            indices.append(idx)
        return indices

    def _construct_solution(self):
        params = []
        for i, (low, high) in enumerate(self.bounds):
            levels = np.linspace(0, 99, 100, dtype=int)
            probs = self.pheromone[i, levels] ** self.alpha
            probs /= probs.sum()
            chosen_level = np.random.choice(levels, p=probs)
            value = low + (chosen_level / 99.0) * (high - low)
            params.append(value)
        return np.array(params)

    def evaluate(self, position):
        if self.custom_eval is not None:
            return self.custom_eval(position)
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), 
                      validation_data=(self.X_val, self.y_val), callbacks=[early_stopping], verbose=0)
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self, max_iter):
        best_params = None
        best_score = -float('inf')
        for iteration in range(max_iter):
            solutions = []
            scores = []
            for _ in range(self.n_ants):
                params = self._construct_solution()
                score = self.evaluate(params)
                solutions.append(params)
                scores.append(score)
                if score > best_score:
                    best_score = score
                    best_params = params
            self.best_scores_history.append(best_score)
            self.best_positions_history.append(best_params.copy())
            self.pheromone *= (1 - self.tau)
            for params, score in zip(solutions, scores):
                indices = self._discretize_params(params)
                for i, idx in enumerate(indices):
                    self.pheromone[i, idx] += score
        return best_params, best_score

class FireflyAlgorithm:
    def __init__(self, n_fireflies, bounds, model_type, input_dim, output_dim, X_train, y_train, X_val, y_val, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_fireflies = n_fireflies
        self.bounds = bounds
        self.n_params = len(bounds)
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.positions = np.array([np.random.uniform([low for low, high in bounds], 
                                                     [high for low, high in bounds], 
                                                     self.n_params) for _ in range(n_fireflies)])
        self.alpha = 0.5
        self.beta0 = 1.0
        self.gamma = 1.0
        self.best_scores_history = []
        self.best_positions_history = []

    def evaluate(self, position):
        if self.custom_eval is not None:
            return self.custom_eval(position)
        if self.model_type == 'lstm':
            model = build_lstm_model(self.input_dim, self.output_dim, 
                                     lstm_units=int(position[0]), dropout_rate=position[1])
            early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
            model.fit(self.X_train, self.y_train, epochs=5, batch_size=int(position[2]), 
                      validation_data=(self.X_val, self.y_val), callbacks=[early_stopping], verbose=0)
            score = model.evaluate(self.X_val, self.y_val, verbose=0)[1]
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self, max_iter):
        best_params = None
        best_score = -float('inf')
        for iteration in range(max_iter):
            scores = []
            for i in range(self.n_fireflies):
                params = self.positions[i]
                score = self.evaluate(params)
                scores.append(score)
                if score > best_score:
                    best_score = score
                    best_params = params.copy()
            self.best_scores_history.append(best_score)
            self.best_positions_history.append(best_params.copy())
            for i in range(self.n_fireflies):
                for j in range(self.n_fireflies):
                    if scores[j] > scores[i]:
                        r = np.sum((self.positions[i] - self.positions[j]) ** 2)
                        beta = self.beta0 * np.exp(-self.gamma * r)
                        self.positions[i] += beta * (self.positions[j] - self.positions[i]) + \
                                             self.alpha * (np.random.uniform(-0.5, 0.5, self.n_params))
                        for k, (low, high) in enumerate(self.bounds):
                            self.positions[i][k] = np.clip(self.positions[i][k], low, high)
        return best_params, best_score

class BeeSwarm:
    def __init__(self, n_bees, bounds, model_type='lstm', input_dim=5000, output_dim=4, 
                 X_train=None, y_train=None, X_val=None, y_val=None, max_iter=2, custom_eval=None):
        self.custom_eval = custom_eval
        self.n_bees = n_bees
        self.bounds = bounds
        self.model_type = model_type
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.max_iter = max_iter
        self.best_solution = None
        self.best_fitness = -float('inf')
        self.fitness_history = []

    def evaluate_fitness(self, params):
        if self.custom_eval is not None:
            return self.custom_eval(params)
        lstm_units = int(params[0])
        dropout_rate = params[1]
        batch_size = int(params[2])

        model = build_lstm_model(self.input_dim, self.output_dim, lstm_units=lstm_units, dropout_rate=dropout_rate)
        X_train_dense = self.X_train.toarray() if hasattr(self.X_train, 'toarray') else self.X_train
        X_val_dense = self.X_val.toarray() if hasattr(self.X_val, 'toarray') else self.X_val

        early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True)
        model.fit(X_train_dense, self.y_train, epochs=5, batch_size=batch_size, 
                  validation_data=(X_val_dense, self.y_val), callbacks=[early_stopping], verbose=0)
        score = model.evaluate(X_val_dense, self.y_val, verbose=0)[1]
        
        tf.keras.backend.clear_session()
        gc.collect()
        return score

    def optimize(self, max_iter):
        population = np.random.uniform(
            [b[0] for b in self.bounds],
            [b[1] for b in self.bounds],
            (self.n_bees, len(self.bounds))
        )

        for iteration in range(max_iter):
            fitness_values = np.array([self.evaluate_fitness(bee) for bee in population])
            self.fitness_history.append(np.max(fitness_values))

            best_idx = np.argmax(fitness_values)
            if fitness_values[best_idx] > self.best_fitness:
                self.best_fitness = fitness_values[best_idx]
                self.best_solution = population[best_idx].copy()

            n_elite = max(1, int(0.2 * self.n_bees))
            elite_indices = np.argsort(fitness_values)[-n_elite:]
            elite_sites = population[elite_indices]

            new_population = []
            for site in elite_sites:
                for _ in range(2):
                    perturbation = np.random.uniform(-0.1, 0.1, len(self.bounds))
                    new_bee = np.clip(site + perturbation, [b[0] for b in self.bounds], [b[1] for b in self.bounds])
                    new_population.append(new_bee)
            
            remaining_bees = self.n_bees - len(new_population)
            scout_bees = np.random.uniform(
                [b[0] for b in self.bounds],
                [b[1] for b in self.bounds],
                (remaining_bees, len(self.bounds))
            )
            population = np.vstack([new_population, scout_bees])

        return self.best_solution, self.best_fitness

    @property
    def best_scores_history(self):
        return self.fitness_history