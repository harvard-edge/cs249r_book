// Public labels and links are authored here, never supplied by a page or backup.
// Keep these in sidebar order. Unindented chapters count toward the volume alone.
// catalog.test.mjs checks routes and part assignments against the Quarto books.
// Only published volumes count toward the series. Match the web palette
// in books/shared/assets/styles/_brand.scss when adding an edition.
export const volumes = new Map([
  ['vol1', {numeral: 'I', color: '#A51C30', title: 'Introduction to Machine Learning Systems'}],
  ['vol2', {numeral: 'II', color: '#1F407A', title: 'Scaling Machine Learning Systems'}],
  ['vol3', {numeral: 'III', color: '#581C87', title: 'Agentic Machine Learning Systems'}],
  ['vol4', {numeral: 'IV', color: '#065F46', title: 'Physical AI'}],
]);

const books = new Map();

function book(volume, populate) {
  const chapters = [], groups = [];
  let part = '';
  function chapter(id, title, name) {
    chapters.push(Object.freeze({id, title, name, part, path: `/${volume}/${id}/${id}.html`}));
  }
  function group(id, slug, title, name, addChapters) {
    groups.push(Object.freeze({id, title, name, path: `/${volume}/parts/${slug}.html`}));
    part = id;
    addChapters();
    part = '';
  }
  populate(chapter, group);
  books.set(volume, {chapters: Object.freeze(chapters), groups: Object.freeze(groups)});
}

export function catalog(volume) {
  return books.get(volume)?.chapters ?? [];
}

export function parts(volume) {
  return books.get(volume)?.groups ?? [];
}

book('vol1', (chapter, group) => {
  chapter('01_introduction', 'Introduction', 'Systems Explorer');
  group('vol1-foundations', 'foundations_principles', 'Part I: Foundations', 'Foundation Builder', () => {
    chapter('02_system_paradigms', 'System Paradigms', 'Paradigm Shift');
    chapter('03_ml_lifecycle', 'ML Lifecycle', 'Full Cycle');
    chapter('04_data_engineering', 'Data Engineering', 'Pipeline Builder');
  });
  group('vol1-development', 'build_principles', 'Part II: Development', 'Model Maker', () => {
    chapter('05_nn_computation', 'Neural Computation', 'Neural Spark');
    chapter('06_nn_architectures', 'Network Architectures', 'Layer Architect');
    chapter('07_frameworks', 'ML Frameworks', 'Framework Forge');
    chapter('08_training', 'Model Training', 'Gradient Climber');
  });
  group('vol1-optimization', 'optimize_principles', 'Part III: Optimization', 'Efficiency Scout', () => {
    chapter('09_data_selection', 'Data Selection', 'Data Curator');
    chapter('10_model_compression', 'Model Compression', 'Model Sculptor');
    chapter('11_hw_acceleration', 'Hardware Acceleration', 'Silicon Sprint');
    chapter('12_benchmarking', 'Benchmarking', 'Fair Measure');
  });
  group('vol1-deployment', 'deploy_principles', 'Part IV: Deployment', 'Production Pilot', () => {
    chapter('13_model_serving', 'Model Serving', 'Request Router');
    chapter('14_ml_ops', 'ML Operations', 'Pulse Keeper');
    chapter('15_responsible_engr', 'Responsible Engineering', 'Balanced Impact');
  });
  chapter('16_conclusion', 'Conclusion', 'Systems Summit');
});

book('vol2', (chapter, group) => {
  chapter('01_introduction', 'Introduction', 'Fleet Explorer');
  group('vol2-fleet', 'fleet_principles', 'Part I: The Fleet', 'Fleet Builder', () => {
    chapter('02_compute_infrastructure', 'Compute Infrastructure', 'Compute Cluster');
    chapter('03_network_fabrics', 'Network Fabrics', 'Fabric Weaver');
    chapter('04_data_storage', 'Data Storage', 'Data Vault');
  });
  group('vol2-distributed', 'distributed_ml_principles', 'Part II: Distributed ML', 'Parallel Pioneer', () => {
    chapter('05_collective_communication', 'Collective Communication', 'Ring Relay');
    chapter('06_distributed_training', 'Distributed Training', 'Parallel Paths');
    chapter('07_fault_tolerance', 'Fault Tolerance', 'Checkpoint Rescue');
    chapter('08_fleet_orchestration', 'Fleet Orchestration', 'Fleet Conductor');
  });
  group('vol2-deployment', 'deployment_principles', 'Part III: The Fleet in Production', 'Fleet Operator', () => {
    chapter('09_performance_engineering', 'Fleet Efficiency', 'Bottleneck Hunter');
    chapter('10_inference', 'Serving at Scale', 'Batch Builder');
    chapter('11_edge_intelligence', 'Edge Intelligence', 'Edge Runner');
    chapter('12_ops_scale', 'ML Operations at Scale', 'Mission Control');
  });
  group('vol2-responsible', 'responsible_fleet_principles', 'Part IV: The Responsible Fleet', 'Fleet Steward', () => {
    chapter('13_security_privacy', 'Security & Privacy', 'Privacy Shield');
    chapter('14_robust_ai', 'Robust AI', 'Stress Test');
    chapter('15_sustainable_ai', 'Sustainable AI', 'Green Compute');
    chapter('16_responsible_ai', 'Responsible AI', 'Balance Point');
  });
  chapter('17_conclusion', 'Conclusion', 'Fleet Navigator');
});

book('vol3', (chapter, group) => {
  chapter('01_introduction', 'Introduction', 'Agent Explorer');
  group('vol3-model', 'model_principles', 'Part I: The Model', 'Model Explorer', () => {
    chapter('02_foundation_model', 'The Foundation Model', 'Model Core');
    chapter('03_test_time_compute', 'Test-Time Compute', 'Reasoning Budget');
  });
  group('vol3-memory', 'memory_principles', 'Part II: Agent Memory', 'Memory Mapper', () => {
    chapter('04_context_engineering', 'Context Engineering', 'Context Window');
    chapter('05_kv_cache', 'KV Cache Management', 'Cache Keeper');
    chapter('06_long_term_memory', 'Long-Term Memory', 'Memory Archive');
  });
  group('vol3-tools', 'tool_use_principles', 'Part III: Tool Use', 'Tool Smith', () => {
    chapter('07_tool_calling', 'Tool Calling', 'Tool Belt');
    chapter('08_sandboxes', 'Agent Sandboxes', 'Sandbox Guard');
    chapter('09_security', 'Agent Security', 'Trust Boundary');
  });
  group('vol3-runtime', 'runtime_principles', 'Part IV: The Agent Runtime', 'Runtime Ranger', () => {
    chapter('10_agent_harness', 'The Agent Harness', 'Harness Builder');
    chapter('11_durable_execution', 'Durable Execution', 'Durable State');
    chapter('12_failure_recovery', 'Failure Recovery', 'Path Repair');
    chapter('13_evaluation', 'Agent Evaluation', 'Trial Run');
    chapter('14_agent_operations', 'Operating Agents', 'Agent Watch');
  });
  group('vol3-learning', 'learning_principles', 'Part V: Learning from Trajectories', 'Learning Loop', () => {
    chapter('15_trajectory_curation', 'Trajectory Curation', 'Trail Curator');
    chapter('16_fine_tuning', 'Trajectory Fine-Tuning', 'Fine Tuner');
    chapter('17_rlvr', 'Reinforcement Learning from Verifiable Rewards', 'Reward Signal');
  });
  group('vol3-scale', 'scale_principles', 'Part VI: Agents at Scale', 'Scale Scout', () => {
    chapter('18_multi_agent', 'Multi-Agent Coordination', 'Team Relay');
    chapter('19_agent_economics', 'Agent Economics', 'Token Budget');
  });
  group('vol3-synthesis', 'synthesis_principles', 'Part VII: Synthesis', 'Agent Synthesis', () => {
    chapter('20_conclusion', 'Conclusion', 'Agent Atlas');
  });
});

book('vol4', (chapter, group) => {
  chapter('01_boundary', 'The Causal Boundary', 'Causal Explorer');
  group('vol4-part1', 'anatomy_principles', 'Part I: The Machine Anatomy', 'Machine Anatomy', () => {
    chapter('02_body', 'The Physical Body', 'Balancing Act');
    chapter('03_brain', 'The Cognitive Brain', 'Robot Brain');
    chapter('04_nervous', 'The Nervous System', 'Signal Path');
  });
  group('vol4-part2', 'teaching_principles', 'Part II: Teaching the Machine', 'Machine Mentor', () => {
    chapter('05_data', 'Physical Data', 'Motion Capture');
    chapter('06_training', 'Policy Training', 'Policy Coach');
    chapter('07_evaluation', 'Closed-Loop Evaluation', 'Loop Test');
  });
  group('vol4-part3', 'running_principles', 'Part III: Running the Machine', 'Motion in Action', () => {
    chapter('08_perception', 'Sensor Perception', 'Sensor Sight');
    chapter('09_memory', 'Spatial Memory', 'Spatial Map');
    chapter('10_intent', 'Grounded Intent', 'Intent Anchor');
    chapter('11_planning', 'Trajectory Planning', 'Route Planner');
    chapter('12_enforcement', 'Safety Enforcement', 'Safety Gate');
    chapter('13_placement', 'Workload Placement', 'Workload Compass');
  });
  group('vol4-part4', 'governing_principles', 'Part IV: Governing the Machine', 'Machine Steward', () => {
    chapter('14_intervention', 'Supervisory Intervention', 'Override Switch');
    chapter('15_verification', 'Adversarial Verification', 'Fault Finder');
    chapter('16_release', 'Deployment Release', 'Launch Pad');
    chapter('17_responsibility', 'Responsible Physical AI', 'Duty of Care');
  });
  chapter('18_frontier', 'Engineering Physical AI', 'Physical Frontier');
});
