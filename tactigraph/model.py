"""GNN layers and pooling (owner: C).

Planned contents:

* Relational transformer: 3-4 layers, each a ``HeteroConv`` that sums one
  ``TransformerConv(..., edge_dim=..., root_weight=False)`` per relation in
  ``tactigraph.graphs.EDGE_TYPES``, followed by a shared root transform W0, a
  ReLU, a residual connection and a LayerNorm::

      h <- LayerNorm(h + ReLU(W0 h + sum_r sum_u alpha^r_vu (V_r h_u + E_r e_uv)))

  Edge features enter both the attention scores and the messages; reverse
  relations have their own weights.
* Gated-sum pooling, ``sum_v sigmoid(W_i h_v) * tanh(W_j h_v)``: first pieces
  into position vectors (along ``tactigraph.graphs.MEMBERSHIP_EDGE``), then
  main-line and branch positions into two graph vectors with separate weights
  (the branch vector is zero when a graph has no branch positions).
* Prediction head: ``y_hat = mu + s_y * MLP([main || branch])``, where mu and
  s_y are the training mean and s.d. of the ratings.

Build against ``tactigraph.graphs.make_dummy_graph()`` until the real graph
builder lands, and read feature sizes from ``NODE_DIM`` / ``EDGE_DIMS``. All
GNN variants share one hidden width; report parameter counts.

Parameter-count caveat: ``TransformerConv`` allocates its ``lin_skip`` weights
even with ``root_weight=False`` and then never uses them, so leave every
``lin_skip`` parameter out of the reported counts.
"""
