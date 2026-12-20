import json

import numpy as np
import pytest
import torch

from codesign.builder import BuilderConfig, builder_inputs, sample_designs, update_builder
from codesign.models import STOP, Builder, Controller
from codesign.morph import N_MAX, WHEEL, Design, random_design
from codesign.ppo import PPOConfig, ppo_update, run_episodes
from codesign.sim import TASKS, Sim, SimConfig
from codesign.train import Archive, TrainConfig, centered_ranks, fitness, train


def car():
    return Design().add(0, 4, WHEEL, 1).add(0, 5, WHEEL, 1)


def controller_inputs(design, seed=0):
    sim = Sim(design, "push", seed)
    return (torch.from_numpy(sim.obs())[None], torch.from_numpy(design.node_mask())[None],
            torch.from_numpy(design.tree_dist())[None], torch.from_numpy(design.act_mask())[None])


def test_controller_ignores_padding_and_unactuated_parts():
    torch.manual_seed(0)
    model = Controller()
    obs, mask, dist, act_mask = controller_inputs(car())
    mu, value = model(obs, mask, dist)
    noisy = obs.clone()
    noisy[:, 3:] = torch.randn_like(noisy[:, 3:])
    mu2, value2 = model(noisy, mask, dist)
    assert torch.allclose(mu[:, :3], mu2[:, :3], atol=1e-5)
    assert torch.allclose(value, value2, atol=1e-5)

    action, logp, _ = model.act(obs, mask, dist, act_mask)
    assert (action[~act_mask] == 0).all()
    logp2, _, _ = model.evaluate(obs, mask, dist, act_mask, action)
    assert torch.allclose(logp, logp2, atol=1e-5)
    # the chassis (unactuated) contributes nothing to the log-probability
    moved = action.clone()
    moved[0, 0] = 3.0
    assert torch.allclose(model.evaluate(obs, mask, dist, act_mask, moved)[0], logp2)


def test_rollout_batch_shapes_and_returns():
    torch.manual_seed(0)
    model = Controller()
    cfg = SimConfig(max_steps=30)
    rng = np.random.default_rng(0)
    episodes = [(random_design(rng), TASKS[k % len(TASKS)], k) for k in range(5)]
    res = run_episodes(model, episodes, cfg, record=True, ppo=PPOConfig())
    batch = res["batch"]
    n = int(res["steps"].sum())
    assert len(res["scores"]) == 5 and n == len(batch["obs"]) == len(batch["ret"])
    assert batch["dist"].shape == (n, N_MAX, N_MAX) and batch["mask"].dtype == bool
    assert all(np.isfinite(v).all() for v in batch.values())
    stats = ppo_update(model, torch.optim.Adam(model.parameters(), 3e-4), batch, PPOConfig())
    assert np.isfinite(stats["kl"])


def test_builder_only_samples_legal_designs_and_logp_matches():
    torch.manual_seed(1)
    model = Builder()
    designs, traj = sample_designs(model, task_id=0, n=64)
    assert len(designs) == 64
    for d in designs:
        assert 2 <= d.n <= N_MAX
        assert Design.from_nodes(d.nodes()) == d
    first = traj["feats"][:64]
    assert (traj["action"][:64, 0] != STOP).all()  # cannot stop with a bare chassis
    assert not traj["allow_stop"][:64].any() and first.shape[0] == 64
    assert len(set(designs)) > 20

    _, logp, entropy, _ = model(
        *(torch.from_numpy(traj[k]) for k in ("feats", "mask", "dist", "valid", "allow_stop")),
        action=torch.from_numpy(traj["action"]))
    assert torch.allclose(logp, torch.from_numpy(traj["logp"]), atol=1e-4)
    assert (entropy > 0).all()


def test_builder_learns_a_simple_preference():
    """Reward designs for having many wheels; the Builder should add more."""
    torch.manual_seed(0)
    model = Builder()
    cfg = BuilderConfig(lr=1e-3)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    def wheels(designs):
        return np.array([sum(k == WHEEL for k in d.kind) for d in designs], dtype=np.float64)

    before = wheels(sample_designs(model, 0, 64)[0]).mean()
    for _ in range(40):
        designs, traj = sample_designs(model, 0, 48)
        update_builder(model, opt, traj, centered_ranks(wheels(designs)), cfg)
    after = wheels(sample_designs(model, 0, 64)[0]).mean()
    assert after > before + 1.0


def test_builder_inputs_force_stop_when_nothing_fits():
    d = Design()
    assert builder_inputs(d, 0)[4] is False
    assert builder_inputs(d.add(0, 4, WHEEL, 0), 0)[4] is True


def test_centered_ranks():
    assert list(centered_ranks([5.0, 1.0, 3.0])) == [1.0, -1.0, 0.0]
    assert list(centered_ranks([2.0, 2.0, 2.0])) == [0.0, 0.0, 0.0]
    assert centered_ranks([1.0, 1.0, 9.0])[0] == centered_ranks([1.0, 1.0, 9.0])[1] == -0.5


def test_fitness_penalises_spread_and_parts():
    cfg = TrainConfig()
    assert fitness([100, 100], car(), cfg) == pytest.approx(100 - 2 * cfg.part_cost)
    assert fitness([50, 150], car(), cfg) < fitness([100, 100], car(), cfg)
    bigger = car().add(0, 2, WHEEL, 0)
    assert fitness([100, 100], bigger, cfg) < fitness([100, 100], car(), cfg)


def test_archive_keeps_best_per_cell_and_refreshes_same_design():
    archive = Archive()
    a = car()
    b = Design().add(0, 0, WHEEL, 1).add(0, 1, WHEEL, 1)  # same cell, different design
    assert archive.consider(a, 10.0, 0, [10.0])
    assert not archive.consider(b, 5.0, 1, [5.0])
    assert archive.consider(b, 20.0, 1, [20.0])
    assert archive.consider(b, 3.0, 2, [3.0])  # re-scoring the elite may lower it
    assert archive.best()["fitness"] == 3.0 and len(archive.cells) == 1


@pytest.mark.parametrize("builder", ["ppo", "evo"])
def test_training_loop_end_to_end(tmp_path, builder):
    cfg = TrainConfig(task="locomote", builder=builder, out=str(tmp_path / builder), workers=2,
                      n_outer=2, batch_designs=6, n_promote=2, n_explore=1, n_reeval=1,
                      screen_episodes=1, eval_episodes=2, inner_updates=1, inner_envs=2,
                      shared_updates=1, shared_episodes=4, pretrain_updates=1,
                      final_top=2, final_updates=1, final_episodes=2)
    result = train(cfg)
    rows = [json.loads(line) for line in (tmp_path / builder / "log.jsonl").read_text().splitlines()]
    assert [r["it"] for r in rows] == [0, 1]
    assert all(np.isfinite(r["archive_best"]) for r in rows)
    assert result["final"] and (tmp_path / builder / "final.pkl").exists()
    assert 0 < rows[0]["env_steps"] < rows[1]["env_steps"] == result["env_steps"]
    assert "holdout_best" not in rows[0] and np.isfinite(rows[1]["holdout_best"])


TINY = dict(workers=2, n_outer=5, batch_designs=6, n_promote=2, n_explore=1, n_reeval=1,
            screen_episodes=1, eval_episodes=2, inner_updates=1, inner_envs=2,
            shared_updates=1, shared_episodes=4, pretrain_updates=1, final_top=1,
            final_updates=1, final_episodes=2, holdout_every=1, holdout_top=1,
            holdout_episodes=2)


def test_step_budget_stops_the_search(tmp_path):
    cfg = TrainConfig(task="course", builder="random", out=str(tmp_path / "r"),
                      **{**TINY, "max_env_steps": 1})
    result = train(cfg)
    rows = [json.loads(line) for line in (tmp_path / "r" / "log.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and "holdout_best" in rows[0]
    assert json.loads((tmp_path / "r" / "final.json").read_text())["env_steps"] == \
        result["env_steps"]


def test_bool_flags_parse():
    import argparse

    from codesign.train import add_config_args
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    assert parser.parse_args(["--rotate_eval_seeds", "false"]).rotate_eval_seeds is False
    assert parser.parse_args([]).rotate_eval_seeds is True


def test_compare_grid_and_plot(tmp_path):
    import argparse

    from codesign.compare import load_runs, mean_ci, plot, run_grid, summarize
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.30 / np.sqrt(3))
    args = argparse.Namespace(task="locomote", methods=["random", "evo"], seeds=[0, 1],
                              out=str(tmp_path))
    extra = {**TINY, "n_outer": 2}
    run_grid(args, extra)
    groups = load_runs(tmp_path)
    assert sorted(groups) == ["evo", "random"] and all(len(v) == 2 for v in groups.values())
    assert plot(tmp_path).exists()
    assert "| evo | 2 |" in summarize(groups)
    run_grid(args, extra)  # finished runs are skipped, not retrained
