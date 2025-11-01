import gymnasium as gym
from keras import models
from keras import layers
from keras.optimizers import Adam
from collections import deque
import random
import numpy as np
import os


class MountainCarTrainer:
    def __init__(self, env, config=None):
        self.env = env
        self.gamma = 0.99
        
        # Load config or use defaults
        if config is None:
            config = {}
        
        self.epsilon = config.get('epsilon', 1)
        self.epsilon_decay = config.get('epsilon_decay', 0.05)
        self.epsilon_min = config.get('epsilon_min', 0.01)
        self.learningRate = config.get('learning_rate', 0.001)
        self.episodeNum = config.get('episodes', 400)
        self.iterationNum = config.get('max_iterations', 201)
        self.numPickFromBuffer = config.get('batch_size', 32)
        
        self.replayBuffer = deque(maxlen=20000)
        self.trainNetwork = self.createNetwork()
        self.targetNetwork = self.createNetwork()
        self.targetNetwork.set_weights(self.trainNetwork.get_weights())
        
        # Metrics tracking
        self.training_history = {
            'episodes': [],
            'rewards': [],
            'epsilon': [],
            'max_positions': [],
            'iterations': [],
            'success': []
        }
        
        # Callbacks
        self.on_episode_end = None
        self.on_training_end = None
    
    def createNetwork(self):
        model = models.Sequential()
        state_shape = self.env.observation_space.shape
        
        model.add(layers.Dense(24, activation='relu', input_shape=state_shape))
        model.add(layers.Dense(48, activation='relu'))
        model.add(layers.Dense(self.env.action_space.n, activation='linear'))
        model.compile(loss='mse', optimizer=Adam(learning_rate=self.learningRate))
        return model
    
    def getBestAction(self, state):
        self.epsilon = max(self.epsilon_min, self.epsilon)
        
        if np.random.rand(1) < self.epsilon:
            action = np.random.randint(0, 3)
        else:
            action = np.argmax(self.trainNetwork.predict(state, verbose=0)[0])
        
        return action
    
    def trainFromBuffer(self):
        if len(self.replayBuffer) < self.numPickFromBuffer:
            return
        
        samples = random.sample(self.replayBuffer, self.numPickFromBuffer)
        
        states = []
        newStates = []
        for sample in samples:
            state, action, reward, new_state, done = sample
            states.append(state)
            newStates.append(new_state)
        
        newArray = np.array(states)
        states = newArray.reshape(self.numPickFromBuffer, 2)
        
        newArray2 = np.array(newStates)
        newStates = newArray2.reshape(self.numPickFromBuffer, 2)
        
        targets = self.trainNetwork.predict(states, verbose=0)
        new_state_targets = self.targetNetwork.predict(newStates, verbose=0)
        
        i = 0
        for sample in samples:
            state, action, reward, new_state, done = sample
            target = targets[i]
            if done:
                target[action] = reward
            else:
                Q_future = max(new_state_targets[i])
                target[action] = reward + Q_future * self.gamma
            i += 1
        
        self.trainNetwork.fit(states, targets, epochs=1, verbose=0)
    
    def runEpisode(self, eps, render=False):
        state, _ = self.env.reset()
        currentState = state.reshape(1, 2)
        rewardSum = 0
        max_position = -99
        
        for i in range(self.iterationNum):
            bestAction = self.getBestAction(currentState)
            
            if render:
                self.env.render()
            
            new_state, reward, terminated, truncated, _ = self.env.step(bestAction)
            done = terminated or truncated
            new_state = new_state.reshape(1, 2)
            
            if new_state[0][0] > max_position:
                max_position = new_state[0][0]
            
            if new_state[0][0] >= 0.5:
                reward += 10
            
            self.replayBuffer.append([currentState, bestAction, reward, new_state, done])
            self.trainFromBuffer()
            
            rewardSum += reward
            currentState = new_state
            
            if done:
                break
        
        success = i < 199
        
        # Update metrics
        self.training_history['episodes'].append(eps)
        self.training_history['rewards'].append(rewardSum)
        self.training_history['epsilon'].append(max(self.epsilon_min, self.epsilon))
        self.training_history['max_positions'].append(max_position)
        self.training_history['iterations'].append(i)
        self.training_history['success'].append(success)
        
        # Sync networks
        self.targetNetwork.set_weights(self.trainNetwork.get_weights())
        
        # Update epsilon
        self.epsilon -= self.epsilon_decay
        
        # Callback
        if self.on_episode_end:
            self.on_episode_end(eps, {
                'reward': rewardSum,
                'epsilon': max(self.epsilon_min, self.epsilon),
                'max_position': max_position,
                'iterations': i,
                'success': success
            })
        
        return success, i, rewardSum, max_position
    
    def train(self, render_every=None):
        for eps in range(self.episodeNum):
            render = (render_every is not None) and (eps % render_every == 0)
            success, iterations, reward, max_pos = self.runEpisode(eps, render=render)
            
            if success:
                # Save successful model
                model_path = f'./models/trainNetworkInEPS{eps}.h5'
                os.makedirs('./models', exist_ok=True)
                self.trainNetwork.save(model_path)
        
        if self.on_training_end:
            self.on_training_end(self.training_history)
        
        return self.training_history
    
    def save_model(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.trainNetwork.save(path)
    
    def load_model(self, path):
        self.trainNetwork = models.load_model(path)
        self.targetNetwork.set_weights(self.trainNetwork.get_weights())
