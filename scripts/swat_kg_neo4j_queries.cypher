// Overview: counts by node label.
MATCH (n:KGNode {graph: 'SWaT-A12'})
RETURN labels(n) AS labels, count(*) AS count
ORDER BY count DESC;

// Overview: counts by relation type.
MATCH (:KGNode {graph: 'SWaT-A12'})-[r]->(:KGNode {graph: 'SWaT-A12'})
RETURN type(r) AS relation, count(*) AS count
ORDER BY count DESC;

// Show the graph without stage-membership edges.
MATCH p=(n:KGNode {graph: 'SWaT-A12'})-[r]->(m:KGNode {graph: 'SWaT-A12'})
WHERE type(r) <> 'BELONGS_TO_STAGE'
RETURN p
LIMIT 250;

// Show the P1 stage neighborhood.
MATCH p=(n:KGNode {graph: 'SWaT-A12'})-[r]->(m:KGNode {graph: 'SWaT-A12'})
WHERE n.stage_id = 'P1' OR m.stage_id = 'P1' OR n.id = 'stage::p1' OR m.id = 'stage::p1'
RETURN p
LIMIT 120;

// Show the stage-1 water-flow and control chain.
MATCH p=(n:KGNode {graph: 'SWaT-A12'})-[r*1..4]->(m:KGNode {graph: 'SWaT-A12'})
WHERE n.id = 'signal::mv_101'
  AND m.id IN ['signal::fit_101', 'signal::lit_101', 'signal::p1_state', 'signal::p101_status', 'signal::fit_201']
RETURN p
LIMIT 50;

// Show typed diagnostic relations only.
MATCH p=(n:KGNode {graph: 'SWaT-A12'})-[r]->(m:KGNode {graph: 'SWaT-A12'})
WHERE type(r) IN ['PHYSICAL_FLOW', 'CONTROL_LOGIC', 'FEEDBACK_SIGNAL', 'CAUSAL_LAG']
RETURN p
LIMIT 250;
