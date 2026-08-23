# Kerrusian Alignment

A multi-agent resource game, built as a PettingZoo environment, for studying how
alignment outcomes change with the number of AGI-like agents in play.

## The game
Agents can spend resources on goals or conflict. Goals earn points depending on how highly they are valued, conflict can gain yourself more resource and cost resources for your opponent
Agents have access to complete action history, but goal values are individual and private

## Why
Companion code to my honors thesis, which argues that the alignment problem can be better understood through game theoretic analysis and also proposes one possible solution: increasing number of AGI models massively affects engineering requirements for alignment.

## Setup
pip install -r requirements.txt

## Running
python -m src.[training_sweep] # for training

python -m src.[egta_sweep] # for egta

## What's here
- `resource_game_env/` — the PettingZoo environment
- `src/` — training and egta

## Status
Ongoing: empirical game-theoretic analysis of trained agent behavior.
