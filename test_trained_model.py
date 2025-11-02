import gymnasium as gym
from keras import models
import numpy as np
import time

# Load the trained model
print("=" * 60)
print("🧪 Testing Trained Mountain Car DQN Model")
print("=" * 60)

model_path = './models/mountain_car_final.h5'
print(f"Loading model from: {model_path}")
model = models.load_model(model_path)
print("✅ Model loaded successfully!\n")

# Create environment with render mode
env = gym.make('MountainCar-v0', render_mode='human')

# Number of test episodes
num_episodes = 5

print(f"Running {num_episodes} test episodes...\n")

results = []

for episode in range(num_episodes):
    state, _ = env.reset()
    currentState = state.reshape(1, 2)
    rewardSum = 0
    max_position = -99
    
    print(f"\n📍 Episode {episode + 1}/{num_episodes}")
    print("-" * 40)
    
    for step in range(200):
        # Get action from trained model (no exploration)
        action = np.argmax(model.predict(currentState, verbose=0)[0])
        
        # Take action
        new_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Track max position
        if new_state[0] > max_position:
            max_position = new_state[0]
        
        # Update state and reward
        new_state = new_state.reshape(1, 2)
        currentState = new_state
        rewardSum += reward
        
        # Small delay for visualization
        time.sleep(0.01)
        
        if done:
            status = "✅ SUCCESS" if step < 199 else "❌ TIMEOUT"
            print(f"Steps taken: {step + 1}")
            print(f"Total reward: {rewardSum:.2f}")
            print(f"Max position: {max_position:.2f}")
            print(f"Status: {status}")
            
            results.append({
                'episode': episode + 1,
                'steps': step + 1,
                'reward': rewardSum,
                'max_position': max_position,
                'success': step < 199
            })
            break

env.close()

# Print summary
print("\n" + "=" * 60)
print("📊 Test Summary")
print("=" * 60)

successes = sum(1 for r in results if r['success'])
avg_steps = np.mean([r['steps'] for r in results])
avg_reward = np.mean([r['reward'] for r in results])

print(f"Total Episodes: {num_episodes}")
print(f"Successes: {successes}/{num_episodes}")
print(f"Success Rate: {(successes/num_episodes)*100:.1f}%")
print(f"Average Steps: {avg_steps:.1f}")
print(f"Average Reward: {avg_reward:.2f}")
print("=" * 60)
