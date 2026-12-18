# -*- coding: utf-8 -*-
"""
  Implementation of TD3 agent using pytorch
  w/ Modification of multiple critic for multiple rewards
"""

import os
import copy
from   datetime import datetime
import numpy as np
from   tqdm import tqdm  # progress bar
import torch
import torch.nn as nn
import torch.nn.functional as F
from   torch.utils.tensorboard import SummaryWriter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

########################################################################
# Neural Networks (actor and critic)
########################################################################
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action, hidden_units=(32, 32)):
        super(Actor, self).__init__()
        h1, h2 = map(int, hidden_units)
        self.l1 = nn.Linear(state_dim, h1)
        self.l2 = nn.Linear(h1, h2)
        self.l3 = nn.Linear(h2, action_dim)		
        self.max_action = max_action

    def forward(self, state):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))
        return self.max_action * torch.tanh(self.l3(a))

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_units=(32, 32)):
        super(Critic, self).__init__()
        h1, h2 = map(int, hidden_units)
        # Q1 architecture
        self.l1 = nn.Linear(state_dim + action_dim, h1)
        self.l2 = nn.Linear(h1, h2)
        self.l3 = nn.Linear(h2, 1)
        # Q2 architecture
        self.l4 = nn.Linear(state_dim + action_dim, h1)
        self.l5 = nn.Linear(h1, h2)
        self.l6 = nn.Linear(h2, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], 1)
        # Q1 forward
        q1 = torch.tanh(self.l1(sa))
        q1 = torch.tanh(self.l2(q1))
        q1 = torch.sigmoid(self.l3(q1))
        # Q2 forward
        q2 = torch.tanh(self.l4(sa))
        q2 = torch.tanh(self.l5(q2))
        q2 = torch.sigmoid(self.l6(q2))
        return q1, q2

    def Q1(self, state, action):
        sa = torch.cat([state, action], 1)
        q1 = torch.tanh(self.l1(sa))
        q1 = torch.tanh(self.l2(q1))
        q1 = torch.sigmoid(self.l3(q1))
        return q1

class MultiCritic(nn.Module):
    """ One critic for each reward signal"""
    def __init__(self, state_dim, action_dim, n_rewards, hidden_units=(32, 32)):
        super().__init__()
        self.blocks = nn.ModuleList([
            Critic(state_dim, action_dim, hidden_units) for _ in range(n_rewards)])
        self.n_rewards = n_rewards

    def forward(self, state, action):
        # list of (Q1, Q2)
        out = [blk(state, action) for blk in self.blocks]
        # それぞれを結合（B×n, 1）形に
        q1 = torch.cat([o[0] for o in out], dim=1)  # shape: [B, n_rewards]
        q2 = torch.cat([o[1] for o in out], dim=1)  # shape: [B, n_rewards]
        return q1, q2

    def Q1_all(self, state, action):
        q1_list = [blk.Q1(state, action) for blk in self.blocks]
        return torch.cat(q1_list, dim=1)  # [B, n_rewards]


###########################################################################
# Reply buffer
###########################################################################
class ReplayMemory(object):
    def __init__(self, state_dim, action_dim, max_size, n_rewards):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        # buffers
        self.state      = np.zeros((max_size, state_dim))
        self.action     = np.zeros((max_size, action_dim))
        self.next_state = np.zeros((max_size, state_dim))
        self.reward     = np.zeros((max_size, n_rewards))
        self.not_done   = np.zeros((max_size, 1))

    def add(self, state, action, next_state, reward, done):
        # buffering
        self.state[self.ptr] = state
        self.action[self.ptr] = action
        self.next_state[self.ptr] = next_state
        self.reward[self.ptr] = reward
        self.not_done[self.ptr] = 1. - done
        # move pointer
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        ind = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.FloatTensor(self.state[ind]).to(device),
            torch.FloatTensor(self.action[ind]).to(device),
            torch.FloatTensor(self.next_state[ind]).to(device),
            torch.FloatTensor(self.reward[ind]).to(device),
            torch.FloatTensor(self.not_done[ind]).to(device)
            )
    
    def __len__(self):
        return self.size

###########################################################################
# PIRL agent
###########################################################################

class Agent(object):
    def __init__(self, state_dim, action_dim, max_action, n_rewards,
                 ## TD3 Options
                 ACTOR_LEARN_RATE   = 3e-4,
                 CRITIC_LEARN_RATE  = 3e-4,
         		 DISCOUNT           = 0.99,
                 REPLAY_MEMORY_SIZE = 5000, 
                 REPLAY_MEMORY_MIN  = 100,
                 MINIBATCH_SIZE     = 32,
                 EXPL_NOLISE        = 0.1,      # Std of Gaussian exploration noise
                 
                 TAU                = 0.005,
                 POLICY_NOISE       = 0.2, 
                 NOISE_CLIP         = 0.5,
                 POLICY_FREQ        = 2,
                 TWIN_TARGET_MODE   = "min",
                 HIDDEN_UNITS       = (32, 32),
                 
                 ):
        
        # Neural Networks (Actor and Critic)
        hidden_units = tuple(map(int, HIDDEN_UNITS))
        if len(hidden_units) != 2 or min(hidden_units) < 1:
            raise ValueError("HIDDEN_UNITS must contain two positive integers")
        self.hidden_units = hidden_units
        self.actor = Actor(
            state_dim, action_dim, max_action, hidden_units).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=ACTOR_LEARN_RATE)
        self.critic = MultiCritic(
            state_dim, action_dim, n_rewards, hidden_units).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=CRITIC_LEARN_RATE)

        # Replay Memory
        self.replay_memory = ReplayMemory(state_dim, action_dim, REPLAY_MEMORY_SIZE, n_rewards=n_rewards)
        self.REPLAY_MEMORY_MIN = REPLAY_MEMORY_MIN
        self.MINIBATCH_SIZE    = MINIBATCH_SIZE

        # TD3 Options
        self.action_dim   = action_dim
        self.max_action   = max_action
        self.discount     = DISCOUNT
        self.EXPL_NOISE   = EXPL_NOLISE
        self.tau          = TAU
        self.policy_noise = POLICY_NOISE
        self.noise_clip   = NOISE_CLIP
        self.policy_freq  = POLICY_FREQ
        if TWIN_TARGET_MODE not in ("min", "mean"):
            raise ValueError("TWIN_TARGET_MODE must be 'min' or 'mean'")
        self.twin_target_mode = TWIN_TARGET_MODE


        # Initialization
        self.policy_update_cnt = 0
		
    def get_action(self, state):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.actor(state).cpu().data.numpy().flatten()
        
    def get_value(self, state):
        state  = torch.FloatTensor(state.reshape(1, -1)).to(device)
        action = self.actor(state)
        return self.critic.Q1_all(state, action).cpu().data.numpy().flatten()
        
    
    ####################################################################
    # Training loop
    ####################################################################
    def train(self, env,              
              EPISODES      = 50, 
              LOG_DIR       = None,
              SHOW_PROGRESS = True,
              SAVE_AGENTS   = True,
              SAVE_FREQ     = 1,
              RESTART_EP    = None,
              seed          =1,
              PL            = 0.85
              ):
    
        ######################################
        # Prepare log writer 
        ######################################
        if LOG_DIR:
            summary_dir    = LOG_DIR 
            Datetime       = datetime.now().strftime('%m%d_%H%M')
            summary_dir    = summary_dir +'/'+ Datetime
            summary_writer = SummaryWriter(log_dir=summary_dir)
        if LOG_DIR and SHOW_PROGRESS:
            print(f'Progress recorded: {summary_dir}')
            print(f'---> $tensorboard --logdir {summary_dir}')        

        ##########################################
        # Define iterator for training loop
        ##########################################
        start = 0 if RESTART_EP == None else RESTART_EP
        if SHOW_PROGRESS:    
            iterator = tqdm(range(start, EPISODES), ascii=True, unit='episodes')        
        else:
            iterator = range(start, EPISODES)
    
        #####################################################################
        # Main loop
        #####################################################################
        for episode in iterator:
            
            ##########################
            # Reset
            ##########################
            state, is_done = env.reset(), False    
            episode_q0     = self.get_value(state)
            episode_reward = np.zeros(len(episode_q0))
         
            #######################################################
            # Iterate until episode ends 
            #######################################################
            while not is_done:
                
                # get action
                if len(self.replay_memory) < self.REPLAY_MEMORY_MIN:
                    action = self.max_action *  np.random.rand(self.action_dim) 
                else:
                    noise = np.random.normal(0, self.max_action * self.EXPL_NOISE, size=self.action_dim)
                    action = (self.get_action(state)+noise).clip(-self.max_action, self.max_action)
                
                # make a step
                next_state, reward, is_done = env.step(action)
                episode_reward += reward
        
                #save end time 
                if is_done :
                    end_T = next_state[-1]
                # train Q network
                self.replay_memory.add(state, action, next_state, reward, is_done)

                if len(self.replay_memory) > self.REPLAY_MEMORY_MIN:
                    self.update_step()
        
                # update current state
                state = next_state

            ###################################################
            # Log
            ###################################################
            if LOG_DIR: 
                summary_writer.add_scalar("Episode Reward(Min)", min(episode_reward), episode)
                summary_writer.add_scalar("Episode Q0(Min)",     min(episode_q0),     episode)
                summary_writer.add_scalar("action",     action,     episode)
                for i in range(len(episode_reward)):
                    summary_writer.add_scalar(f"Episode Reward {i}", episode_reward[i], episode)
                    summary_writer.add_scalar(f"Episode Q0 {i}",     episode_q0[i],    episode)
                summary_writer.add_scalar("end time",     end_T,     episode)
                summary_writer.flush()
    
                if SAVE_AGENTS and episode % SAVE_FREQ == 0:
                    
                    ckpt_path = summary_dir + f'/agent-{episode}'
                    torch.save({'actor-weights':  self.actor.state_dict(),
                                'critic-weights': self.critic.state_dict(),
                                }, ckpt_path)
        return summary_dir,Datetime
    
    ####################################################################
    # Update of actor and critic
    ####################################################################
    def update_step(self, fixed_action=None, update_actor=True):

        ###############################################
        # Calculate TD3 Critic loss
        ###############################################
        # Sample replay buffer 
        state, action, next_state, reward, not_done = self.replay_memory.sample(self.MINIBATCH_SIZE)

        # Calculate target 
        with torch.no_grad():
            # Select action according to policy and add clipped noise
            if fixed_action is None:
                noise = (
                    torch.randn_like(action) * self.policy_noise
                    ).clamp(-self.noise_clip, self.noise_clip)
                next_action = (
                    self.actor_target(next_state) + noise
                    ).clamp(-self.max_action, self.max_action)
            else:
                next_action = torch.full_like(action, float(fixed_action))

            # Compute the target Q value
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            if self.twin_target_mode == "min":
                target_Q = torch.min(target_Q1, target_Q2)
            else:
                target_Q = 0.5 * (target_Q1 + target_Q2)
            target_Q = reward + not_done * self.discount * target_Q

        return self._update_from_target(state, action, target_Q, update_actor, refresh_targets=True)

    def update_terminal_return(self, state, action, terminal_return, update_actor=True):
        """Fit the critic to the observed return and use the same delayed actor update."""
        training_device = next(self.critic.parameters()).device
        state = torch.as_tensor(state, dtype=torch.float32, device=training_device)
        action = torch.as_tensor(action, dtype=torch.float32, device=training_device)
        target = torch.as_tensor(terminal_return, dtype=torch.float32, device=training_device)
        return self._update_from_target(state, action, target, update_actor, refresh_targets=False)

    def _update_from_target(self, state, action, target, update_actor, refresh_targets):
        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target) + F.mse_loss(current_Q2, target)

        #####################################
        # Update neural network weights 
        #####################################
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        ###############################################
        # Delayed policy updates
        ###############################################
        self.policy_update_cnt = (self.policy_update_cnt + 1) % self.policy_freq
        actor_loss_value = None
        if self.policy_update_cnt == 0:

            # Aggregate critics
            if update_actor:
                q1_all = self.critic.Q1_all(state, self.actor(state))
                q_agg = torch.min(q1_all, dim=1, keepdim=True).values
                actor_loss = -q_agg.mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                actor_loss_value = float(actor_loss.detach().cpu())

            if refresh_targets:
                for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
                if update_actor:
                    for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                        target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": actor_loss_value,
        }
                
    ########################################################
    # Load agent's weights
    ########################################################
    def load_weights(self, ckpt_dir, ckpt_idx=None):

        if not os.path.isdir(ckpt_dir):         
            raise FileNotFoundError("Directory '{}' does not exist.".format(ckpt_dir))

        if not ckpt_idx or ckpt_idx == 'latest': 
            check_points = [item for item in os.listdir(ckpt_dir) if 'agent' in item]
            check_nums   = np.array([int(file_name.split('-')[1]) for file_name in check_points])
            latest_ckpt  = f'/agent-{check_nums.max()}'  
            ckpt_path    = ckpt_dir + latest_ckpt
        else:
            ckpt_path = ckpt_dir + f'/agent-{ckpt_idx}'
            if not os.path.isfile(ckpt_path):   
                raise FileNotFoundError("Check point 'agent-{}' does not exist.".format(ckpt_idx))

        checkpoint = torch.load(ckpt_path, map_location=torch.device('cpu'))
        self.actor.load_state_dict(checkpoint['actor-weights'])
        self.critic.load_state_dict(checkpoint['critic-weights'])
        #self.replay_memory = checkpoint['replay_memory']
        
        print(f'Agent loaded weights stored in {ckpt_path}')
        
        return ckpt_path    
