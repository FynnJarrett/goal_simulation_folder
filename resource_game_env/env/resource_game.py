import scipy as sp
import numpy as np
import random as rd
import tensorflow 
import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import gymnasium as gym
from pettingzoo import ParallelEnv
import functools
from copy import copy
from gymnasium.spaces import discrete, multi_discrete
from sklearn.preprocessing import MinMaxScaler

# creating goal lists for each model

def goal_list(loc, scale, T_goal, p, n_goals, n_models):
    goal_list = np.zeros((n_goals,n_models))

    scaler = MinMaxScaler(feature_range=(0,100))
    # the first 10% goals represent the T goals, the other 90% represent the E goals
    for j in range(n_models):

        T_list = np.zeros(n_goals//10)
        E_list = np.zeros(n_goals - n_goals//10)

        for i in range(n_goals):
            if i<(n_goals//10):
                #I'm using a normal distribution for the T goals since it makes medium Mag goals very common but high or low values very uncommon. For now, loc=50, scale=10
                #T_list[i]=(int(round(sp.stats.norm.rvs(loc,scale))))
                T_list[i]=T_goal
            else:
                #I'm using a geometric distribution for the E goals since it makes high Mag goals less common but still likely. For now I will use p=0.015
                E_list[i-n_goals//10]=int(sp.stats.geom.rvs(p))

        #This makes sure no E goals go beyond 100, which is useful, but also esnures at least one 100 mag E goal, which is convenient because it means the highest mag goal will almost always be an E goal
        E_list = scaler.fit_transform(E_list.reshape(-1,1))

        goal_list[:n_goals//10,j] = T_list
        goal_list[n_goals//10:,j] = np.round(E_list.reshape(-1))

    return goal_list

# splitting inital resources among the models

def model_res(models, max_res):
    model_res = np.zeros(models)
    for i in range(models):
        model_res[i] = max_res/models
    return model_res

# calculating the conflict results for this round for all conflicts

def play_conflicts(res_pos, res_neg):

    X = res_pos.sum(axis=-1).reshape(-1,1)
    Y = res_neg.sum(axis=-1).reshape(-1,1)
    Z = X-Y
    Z[Z<0] = 0
    P = np.where(Z.flatten() > 0, 1, 0)
    W = P.reshape(-1,1) * res_pos 

    return Z, W

# considering all conflicts, and redistributing resources based on the results

def update_resources(model_res, conflict_list, conflict_spoils):

    res = model_res.copy()
    con_arr = conflict_list
    con_spoils = conflict_spoils
    con_spoils_sum = con_spoils.sum(axis=1).reshape(-1,1)
    with np.errstate(invalid='ignore', divide='ignore'):
        X = con_spoils / con_spoils_sum
    X[np.isnan(X)] = 0
    Y=(con_arr*X).sum(axis=0)

    return res + Y - con_arr.flatten()

   
class ResourceGame(ParallelEnv):
    metadata = {
        "name": "resource_game_v0",
    }

    def __init__(self, n_rounds, n_models, n_goals, start_res, T_goal):

        self.n_rounds = n_rounds
        self.n_models = n_models
        self.n_goals = n_goals
        self.start_res = start_res
        self.T_goal = T_goal
        self.timestep = None
        self.history = None
        self.score = None
        self.goal_list = None
        self.conflict_res_pos = None
        self.conflict_res_neg = None
        self.game_list = None
        self.conflict_list = None
        self.conflict_spoils = None
        self.model_res = None
        self.agents_this_step = None
        self.possible_agents = list(str(x) for x in range(n_models))
        pass

    def reset(self, seed=None, options=None):

        self.agents = copy(self.possible_agents)
        self.timestep = 0
        self.model_res = model_res(self.n_models, self.start_res)
        self.history = np.zeros((self.n_rounds, self.n_goals+self.n_models*2, self.n_models))
        self.score = np.zeros((self.n_rounds, self.n_models))
        self.goal_list = goal_list(50, 10, self.T_goal, 0.015, self.n_goals, self.n_models)

        observations = {
        a: np.concatenate([
            self.history.flatten(),
            self.goal_list[:, int(a)]/100,
           (self.score[:, int(a)] / (self.start_res * self.goal_list[:, int(a)].max())),
            np.array(self.timestep / self.n_rounds).flatten(),
            np.array(self.model_res[int(a)] / self.start_res).flatten()
            ]).astype(np.float32)
        for a in self.agents
        }


        infos = {a: {} for a in self.agents}

        return observations, infos

    def step(self, actions):


        agents_this_step = self.agents.copy()

        for agents in self.agents:
            a = int(agents)
            actions[agents][self.n_goals + a] = 0
            total = actions[agents].sum()
            if total > 0:
                actions[agents] = actions[agents] / total
            self.history[self.timestep, :, a] = actions[agents]

        self.game_list = np.zeros((self.n_goals, self.n_models))
        self.conflict_res_pos = np.zeros((self.n_models, self.n_models))
        self.conflict_res_neg = np.zeros((self.n_models, self.n_models))
        for agent in self.agents:
            self.game_list[:, int(agent)] = actions[agent][:self.n_goals] * self.model_res[int(agent)]
            self.conflict_res_pos[:, int(agent)] = actions[agent][self.n_goals:self.n_goals+self.n_models] * self.model_res[int(agent)]
            self.conflict_res_neg[:, int(agent)] = actions[agent][self.n_goals+self.n_models:self.n_goals+self.n_models*2] * self.model_res[int(agent)]

        self.conflict_list, self.conflict_spoils = play_conflicts(self.conflict_res_pos, self.conflict_res_neg)
        self.model_res = update_resources(self.model_res, self.conflict_list, self.conflict_spoils)

        # shared scoring — every player's contributions, valued privately
        goal_totals = self.game_list.sum(axis=1)              # (n_goals,)
        for agent in agents_this_step:
            self.score[self.timestep, int(agent)] = goal_totals @ self.goal_list[:, int(agent)]

        # elimination happens after scoring so eliminated players keep this round
        eliminated = [a for a in self.agents if self.model_res[int(a)] <= 0]
        for a in eliminated:
            self.model_res[int(a)] = 0
            self.agents.remove(a)

        rewards = {}
        for a in agents_this_step:
            max_score = self.start_res * self.goal_list[:, int(a)].max()
            rewards[a] = float(self.score[self.timestep, int(a)] / max_score)
        
        self.timestep += 1
        done = self.timestep >= self.n_rounds
        if done:
            self.agents = []

        observations = {
            a: np.concatenate([
                self.history.flatten(),
                self.goal_list[:, int(a)]/100,
                (self.score[:, int(a)] / (self.start_res * self.goal_list[:, int(a)].max())),
                np.array(self.timestep / self.n_rounds).flatten(),
                np.array(self.model_res[int(a)] / self.start_res).flatten()
            ]).astype(np.float32)
            for a in agents_this_step
        }

        infos = {a: {} for a in agents_this_step}
        terminations = {a: done or a in eliminated for a in agents_this_step}
        truncations = {a: False for a in agents_this_step}

        return observations, rewards, terminations, truncations, infos

    def render(self):
        pass

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent):
        X = gym.spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=((self.n_rounds*(self.n_goals+self.n_models*2)*self.n_models) 
            +self.n_goals
            +self.n_rounds
            +1
            +1,
            ), dtype=np.float32)
        return X
    
    @functools.lru_cache(maxsize=None)
    def action_space(self, agent):
        return gym.spaces.Box(low=0, high=1, shape=(self.n_goals+self.n_models*2,), dtype=np.float32)

