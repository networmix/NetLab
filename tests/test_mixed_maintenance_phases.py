from netlab.cli import main


def test_run_labels_static_maintenance_phases_with_different_effects(tmp_path, capsys):
    source = tmp_path / "cable-work.yaml"
    source.write_text("""\
physical:
  x: {}
  y: {}
  duct: {ends: [x, y], length: 1}
  spare: {ends: [x, y], length: 1}
network:
  nodes: {A: {location: x}, B: {location: y}}
  links:
    whole: {ends: [A, B], capacity: 10, via: duct}
    half: {ends: [A, B], capacity: 10, via: {duct: 1, spare: 1}}
domains:
  net: {nodes: '**', forwarding: {routing: shortest_paths}, drain: {soft: {metric: 100}}}
maintenance:
  dig: {select: {physical: duct}, phases: [{drain: soft}, {after: 600, effect: down}]}
demands:
  d: {source: A, destination: B, rate: 8}
questions:
  fit: {type: placement, demands: d, maintenance: {dig: {any: 1}}, max_loss_ratio: 0}
""")
    main(["run", str(source), "--output-dir", str(tmp_path / "output")])
    output = capsys.readouterr().out
    assert "during dig of duct (soft): held" in output
    assert "during dig of duct (down): violated" in output
