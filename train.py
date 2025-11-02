import gymnasium as gym
from mountain_car_trainer import MountainCarTrainer
import os

# Create models directory
os.makedirs('./models', exist_ok=True)

# Initialize environment
env = gym.make('MountainCar-v0')

# Training configuration
config = {
    'episodes': 400,
    'learning_rate': 0.001,
    'epsilon_decay': 0.05,
    'epsilon_min': 0.01,
    'max_iterations': 201,
    'batch_size': 32
}

print("=" * 60)
print("🚗 Mountain Car DQN Training")
print("=" * 60)
print(f"Episodes: {config['episodes']}")
print(f"Learning Rate: {config['learning_rate']}")
print(f"Epsilon Decay: {config['epsilon_decay']}")
print(f"Batch Size: {config['batch_size']}")
print("=" * 60)

# Initialize trainer
trainer = MountainCarTrainer(env, config)

# Training callback
def on_episode_end(episode, metrics):
    if episode % 10 == 0:
        success_str = "✅ Success" if metrics['success'] else "❌ Failed"
        print(f"Episode {episode:3d} | "
              f"Reward: {metrics['reward']:6.2f} | "
              f"Max Pos: {metrics['max_position']:5.2f} | "
              f"Epsilon: {metrics['epsilon']:.3f} | "
              f"{success_str}")

trainer.on_episode_end = on_episode_end

# Train the model
print("\nStarting training...\n")
history = trainer.train()

# Save final model
final_model_path = './models/mountain_car_final.h5'
trainer.save_model(final_model_path)

# Print summary
print("\n" + "=" * 60)
print("✅ Training Complete!")
print("=" * 60)
total_success = sum(history['success'])
success_rate = (total_success / len(history['success'])) * 100
print(f"Total Episodes: {len(history['episodes'])}")
print(f"Total Successes: {total_success}")
print(f"Success Rate: {success_rate:.1f}%")
print(f"Model saved to: {final_model_path}")
print("=" * 60)

env.close()
