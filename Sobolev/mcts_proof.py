import math
import actions3funcs as acts
import numpy as np
from sum_of_norms import sum_of_norms
from ast import literal_eval
from collections import deque
import time
import subprocess
import os
import random
import gc


# Monte Carlo tree search for a chain of analytic bounds on three-factor
# products. States use the ``(splitted, nonsplitted)`` representation documented
# in ``actions3funcs``. Legal edges apply seminorm expansion, Sobolev
# embedding, the Leibniz rule, or a three-factor Holder split. Each MCTS call
# selects one next proof step: it expands unvisited actions, performs random
# rollouts to action-free states, backpropagates their exponent-based rewards,
# and chooses the root child with the best empirical mean. ``proof`` repeats
# that process until it reaches an action-free state, records human-readable
# transition labels, and can export the resulting inequality chain to TeX/PDF.



# the node counter reports allocation volume; TRANGE is the discrete candidate
# grid for Holder exponents; and the cache avoids rebuilding admissible pairs.
TRANGE = tuple(33 / k for k in range(1, 34)) + (math.inf,)
HOLDER_PAIR_CACHE = {}
TREE_NODES_CREATED = 0

def abst(x): return (abs(x[0]), abs(x[1]), abs(x[2]))



def holder_pairs(leb):
	# Enumerate cached (t1,t2) choices whose reciprocal sum leaves a nonnegative
	# reciprocal for the third Holder exponent at output exponent ``leb``.
	pairs = HOLDER_PAIR_CACHE.get(leb)
	if pairs is None:
		pairs = tuple(
			(t1, t2)
			for t1 in TRANGE
			for t2 in TRANGE
			if t1 >= leb and t2 >= leb and 1/t1 + 1/t2 <= 1/leb
		)
		HOLDER_PAIR_CACHE[leb] = pairs
	return pairs


class HolderDomain:
	# Compact, indexable-by-random-offset union of per-term Holder action lists.
	# It avoids materializing another flattened list and supports rejection of
	# actions for which the current node already has a child.

	def __init__(self, entries):
		self.entries = tuple((i, pairs, len(pairs)) for i, pairs in entries if pairs)
		self.total = sum(length for _, _, length in self.entries)

	def __len__(self):
		return self.total

	def random_action(self):
		if self.total == 0:
			return None
		offset = random.randrange(self.total)
		for i, pairs, length in self.entries:
			if offset < length:
				t1, t2 = pairs[offset]
				return (i, t1, t2)
			offset -= length
		return None

	def random_unvisited(self, visited):
		if len(visited) >= self.total:
			return None
		while True:
			action = self.random_action()
			if action not in visited:
				return action



class TreeNode:
	# One proof state plus MCTS statistics. Construction unpacks both state
	# components and derives four action domains: positive-order product norms can
	# be expanded into seminorms; nonzero outer derivatives can use Leibniz;
	# factors below their per-function ``kmax`` can take an embedding step; and
	# zero-order unsplit products can be Holder-split over the cached exponent
	# grid. ``isterminal`` means that all four domains are empty. It does not by
	# itself say whether the requested target exponents were attained.
	def __init__(self, data, kmax, k, p):
		global TREE_NODES_CREATED
		TREE_NODES_CREATED += 1

		self.data = data
		self.children = []
		self.parents = None
		self.nchildren = 0
		self.ancestors = [self]
		# Text attached to the outgoing proof line when this state is exported.
		self.transition = "Initial bound"
		self.nvisit = 0
		self.score = 0


		splitted = self.data[0]; nonsplitted = self.data[1]
		u_spl = [splitted[i][0][1] for i in range(len(splitted))] if splitted != [[]] else [None]
		v_spl = [splitted[i][1][1] for i in range(len(splitted))] if splitted != [[]] else [None]
		w_spl = [splitted[i][2][1] for i in range(len(splitted))] if splitted != [[]] else [None]
		ord_u_spl = [splitted[i][0][0] for i in range(len(splitted))] if splitted != [[]] else [None]
		ord_v_spl = [splitted[i][1][0] for i in range(len(splitted))] if splitted != [[]] else [None]
		ord_w_spl = [splitted[i][2][0] for i in range(len(splitted))] if splitted != [[]] else [None]
		sob_u_spl = [splitted[i][0][2] for i in range(len(splitted))] if splitted != [[]] else [None]
		sob_v_spl = [splitted[i][1][2] for i in range(len(splitted))] if splitted != [[]] else [None]
		sob_w_spl = [splitted[i][2][2] for i in range(len(splitted))] if splitted != [[]] else [None]
		leb_u_spl = [splitted[i][0][3] for i in range(len(splitted))] if splitted != [[]] else [None]
		leb_v_spl = [splitted[i][1][3] for i in range(len(splitted))] if splitted != [[]] else [None]
		leb_w_spl = [splitted[i][2][3] for i in range(len(splitted))] if splitted != [[]] else [None]

		u_nspl = [nonsplitted[i][0][4] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		v_nspl = [nonsplitted[i][0][5] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		w_nspl = [nonsplitted[i][0][6] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		ord_nspl = [nonsplitted[i][0][0] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		ord_u_nspl = [nonsplitted[i][0][1] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		ord_v_nspl = [nonsplitted[i][0][2] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		ord_w_nspl = [nonsplitted[i][0][3] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		sob_nspl = [nonsplitted[i][0][7] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]
		leb_nspl = [nonsplitted[i][0][8] for i in range(len(nonsplitted))] if nonsplitted != [[]] else [None]

		trange = TRANGE
		smnrm_domain_splitt = set()			
		smnrm_domain_nonspl = {i for i in range(len(nonsplitted)) \
								if nonsplitted != [[]] and sob_nspl[i] > 0}
								
		smnrm_domain = smnrm_domain_nonspl.union(smnrm_domain_splitt)
						

		leibniz_domain = {i for i in range(len(nonsplitted)) \
							if max(abst(ord_nspl[i])) > 0 and nonsplitted != [[]]}



		embed_domain_spl = {(0, i, j) for i in range(len(splitted)) for j in [0, 1, 2] \
						if (splitted != [[]] \
						and ((j == 0 and sum(ord_u_spl[i]) + sob_u_spl[i] < kmax[u_spl[i]]) \
						or (j == 1 and sum(ord_v_spl[i]) + sob_v_spl[i] < kmax[v_spl[i]]) \
						or (j == 2 and sum(ord_w_spl[i]) + sob_w_spl[i] < kmax[w_spl[i]])))}
						
		embed_domain_nsp = {(1, i, 0) for i in range(len(nonsplitted)) \
						if (nonsplitted != [[]] \
						and ((sum(ord_nspl[i]) + sum(ord_u_nspl[i]) + sob_nspl[i] < kmax[u_nspl[i]]) \
						and (sum(ord_nspl[i]) + sum(ord_v_nspl[i]) + sob_nspl[i] < kmax[v_nspl[i]]) \
						and (sum(ord_nspl[i]) + sum(ord_w_nspl[i]) + sob_nspl[i] < kmax[w_nspl[i]])))}
						
		embed_domain = embed_domain_nsp.union(embed_domain_spl)
						
						

						
						
		holder_entries = []
		if nonsplitted != [[]]:
			for i in range(len(nonsplitted)):
				if sum(abst(ord_nspl[i])) < 1e-16 and sob_nspl[i] < 1e-16:
					holder_entries.append((i, holder_pairs(leb_nspl[i])))
		holdr_domain = HolderDomain(holder_entries)


		self.actions = {acts.seminorms: smnrm_domain,
						acts.embed: embed_domain,
						acts.Holder: holdr_domain,
						acts.Leibniz: leibniz_domain}
						
		self.visited_actions = {acts.seminorms: set(),
								acts.embed: set(),
								acts.Holder: set(),
								acts.Leibniz: set()}
								

        			
		# Track which fully split summands have reached every function's ``kmax``;
		# this diagnostic is retained on the node separately from action exhaustion.
		MaxReg = len(splitted)*[False]	
		if nonsplitted == [[]]:
			for i in range(len(splitted)):
				if sum(ord_u_spl[i]) + sob_u_spl[i] >= kmax[u_spl[i]] \
				and sum(ord_v_spl[i]) + sob_v_spl[i] >= kmax[v_spl[i]] \
				and sum(ord_w_spl[i]) + sob_w_spl[i] >= kmax[w_spl[i]]:
					MaxReg[i] = True
        			
		self.MaxRe = MaxReg
		self.isterminal = (smnrm_domain == set() \
						   and embed_domain == set() \
						   and len(holdr_domain) == 0 \
						   and leibniz_domain == set())
			
			
					

        						
    

	# Link a materialized successor and cache its complete root-to-child path so
	# a rollout result can be backpropagated without repeatedly following parents.
	def add_child(self, child):
		self.children.append(child)
		self.nchildren += 1
		child.ancestors = [anc for anc in self.ancestors] + child.ancestors
		child.parents = self



def sigmoid(t, s):
	# Piecewise-linear threshold: zero at/below s, one at/above s+0.1, with
	# infinity treated as one. NumPy operations permit scalar or array inputs.
	R = 0.1
	
	
	sigma = 1.0
	
	if t != math.inf:
		f1 = np.where(t >= s + R, 1.0, 0.0)
		f2 = np.where(t >= s, 1.0, 0.0)
		f3 = np.where(t <= s + R, 1.0, 0.0)
		
		sigma = f1 + f2*f3*(t - s)/R
	
	return sigma


        
def UCB(score, nparent, nchild, coeff):
	# Standard Upper Confidence Bound score used in MCTS selection.
	# Unvisited children get infinite priority so every materialized child is
	# explored at least once before pure exploitation starts.
	if nchild == 0: return math.inf
	return score/nchild + coeff*math.sqrt(math.log(nparent)/nchild)
	
def reward(state, kinit, kmax, smax):
	# Score a fully split state by comparing every factor's found Lebesgue
	# exponent with that function's target in ``smax``. Each factor has equal
	# weight; the threshold values are averaged and subtracted from one.
	
	splitted = state[0]
	
	if splitted == [[]]:
		raise ValueError("reward is only defined for fully splitted terminal states")
		return None
	
	pmax = np.zeros((len(splitted), 3))
	for j in range(3):
		pmax[:, j] = np.array([smax[splitted[i][j][1]] for i in range(len(splitted))])
		
	pfound = np.zeros((len(splitted), 3))
	for j in range(3):
		pfound[:, j] = np.array([splitted[i][j][3] for i in range(len(splitted))])
		
	W = np.ones((len(splitted), 3))/(3*len(splitted))
	
	dist_from_proof = 0.0
	for i in range(len(splitted)):
		for j in range(3):
			dist_from_proof += W[i, j]*sigmoid(pfound[i, j], pmax[i, j])
	

	score = 1.0 - dist_from_proof
		
	return score



def best_child(v, coeff):
	# Select the child with maximal UCB score (or maximal empirical mean when
	# `coeff = 0`, which is how the final move is chosen after search).
	UCBs = [(child, UCB(child.score, v.nvisit, child.nvisit, coeff)) for child in v.children]
	UCBs = sorted(UCBs, key = lambda x: x[1])
	if len(UCBs) == 0: return v
	return UCBs[-1][0]



def action_label(state, lemma, action):
	# Convert an internal action tuple into a stable, one-based explanation for
	# the TeX proof. Split terms are numbered before unsplit terms.
	splitted, nonsplitted = state

	def normalized_length(component):
		return 0 if component == [[]] else len(component)

	def overall_term_number(i0, i):
		if i0 == 0:
			return i + 1
		return normalized_length(splitted) + i + 1

	def format_exponent(value):
		if value == math.inf:
			return "infinity"
		return f"{value:g}"

	if lemma == acts.seminorms:
		term_number = normalized_length(splitted) + action + 1
		return f"Expand seminorms on term {term_number}"
	if lemma == acts.embed:
		i0, i, j = action
		term_number = overall_term_number(i0, i)
		if i0 == 0:
			return f"Apply embedding to term {term_number}, factor {j + 1}"
		return f"Apply embedding to term {term_number}"
	if lemma == acts.Leibniz:
		term_number = normalized_length(splitted) + action + 1
		return f"Apply Leibniz rule to term {term_number}"
	i, t1, t2 = action
	term_number = normalized_length(splitted) + i + 1
	base_exponent = nonsplitted[i][0][8]
	_, _, t3 = acts.HolderExponent(base_exponent, t1, t2)
	return (
		f"Apply Holder to term {term_number} with exponents "
		f"({format_exponent(t1)}, {format_exponent(t2)}, {format_exponent(t3)})"
	)
	



def fully_expanded(v):
	# Return true only when every legal action in every lemma domain already has a
	# materialized child. Holder uses its compact domain length for the same test.
	lemmas = [acts.seminorms, acts.embed, acts.Holder, acts.Leibniz]
	
	for lemma in lemmas:
		if lemma == acts.Holder:
			if len(v.actions[lemma]) != len(v.visited_actions[lemma]):
				return False
		elif v.actions[lemma] != v.visited_actions[lemma]:
			return False

	return True
	
	
	
def expand(v, kinit, kmax, smax, k, p): 
	# Materialize one uniformly chosen unvisited action from a randomly chosen
	# nonempty lemma domain. Apply the transformation, absorb weaker duplicate
	# bounds, sort the state, label the edge, mark the action visited, and attach
	# the resulting TreeNode. Holder draws from its compact domain rather than a
	# set; the other domains expose set differences directly.
	lemmas = [acts.seminorms, acts.embed, acts.Holder, acts.Leibniz]
	expandable = []
	
	# Build the list of lemmas that still contain at least one unvisited action.
	for lemma in lemmas:
		if lemma == acts.Holder:
			if len(v.actions[lemma]) != len(v.visited_actions[lemma]):
				expandable.append((lemma, v.actions[lemma]))
		else:
			unvisited = v.actions[lemma] - v.visited_actions[lemma]
			if unvisited:
				expandable.append((lemma, unvisited))
	
	# A node with nothing left to materialize is returned unchanged.
	if not expandable: return v
	
	lemma, domain = random.choice(expandable)

	if lemma != acts.Holder:
		action = random.choice(list(domain))
	
	if lemma == acts.seminorms or lemma == acts.Leibniz:
		bound = lemma(v.data, action)
		bound = acts.absorb_weaker(bound)
		bound = (sorted(bound[0]), sorted(bound[1]))
		newnode = TreeNode(bound, kmax, k, p)
		newnode.transition = action_label(v.data, lemma, action)
		v.visited_actions[lemma].add(action)
		
	
	elif lemma == acts.embed:
		action = random.choice(list(domain))
		
		bound = lemma(v.data, *action)
		bound = acts.absorb_weaker(bound)
		bound = (sorted(bound[0]), sorted(bound[1]))
		newnode = TreeNode(bound, kmax, k, p)
		newnode.transition = action_label(v.data, lemma, action)
		v.visited_actions[lemma].add(action)
		
	else:
		action = domain.random_unvisited(v.visited_actions[lemma])
		
		bound = lemma(v.data, *action)
		bound = acts.absorb_weaker(bound)
		bound = (sorted(bound[0]), sorted(bound[1]))
		newnode = TreeNode(bound, kmax, k, p)
		newnode.transition = action_label(v.data, lemma, action)
		v.visited_actions[lemma].add(action)
	
	v.add_child(newnode)
	return newnode

      

	
def tree_policy(v):
	# MCTS selection/expansion: expand immediately at the first node with an
	# unvisited action; otherwise follow the child with maximal UCB until an
	# action-free node is reached.

	vnew = v

	while not vnew.isterminal:
	

		if fully_expanded(vnew) == False: return expand(vnew, kinit, kmax, smax, k, p)

		else: vnew = best_child(vnew, 1.0)

	return vnew



# Random simulation from a selected node. At each state, repeatedly sample a
# lemma until a nonempty domain is found, apply one random action, normalize the
# resulting bound, and continue from a fresh TreeNode until no action remains.
def default_policy(v, kinit, kmax, smax, k, p):

	lemmas = [acts.seminorms, acts.embed, acts.Holder, acts.Leibniz]
	
	already_proved = []; vnew = v
	
	while not v.isterminal:
		
		not_applicable = True
		splitted = v.data[0]; nonsplitted = v.data[1]
		

		while not_applicable:

			lemma = random.choice(lemmas)
			domain = v.actions[lemma]
			
			if lemma == acts.seminorms or lemma == acts.Leibniz:
				if domain == set(): continue
				i = random.choice(list(domain))
				not_applicable = False
				
				bound = lemma(v.data, i)
				bound = acts.BoundSplittedByNorm(bound)
				bound = acts.absorb_weaker(bound)
				bound = acts.eliminate(bound)
				bound = (sorted(bound[0]), sorted(bound[1]))
				
				already_proved.append(bound)
				vnew = TreeNode(bound, kmax, k, p)
				
			
			elif lemma == acts.embed:
				if domain == set(): continue
				i0, i, j = random.choice(list(domain))
				not_applicable = False
				
				bound = lemma(v.data, i0, i, j)
				bound = acts.BoundSplittedByNorm(bound)
				bound = acts.absorb_weaker(bound)
				bound = acts.eliminate(bound)
				bound = (sorted(bound[0]), sorted(bound[1]))
				
				already_proved.append(bound)
				vnew = TreeNode(bound, kmax, k, p)
					
			else:
				action = domain.random_action()
				if action is None: continue
				i, t1, t2 = action
				not_applicable = False
				
				bound = lemma(v.data, i, t1, t2)
				bound = acts.BoundSplittedByNorm(bound)
				bound = acts.absorb_weaker(bound)
				bound = acts.eliminate(bound)
				bound = (sorted(bound[0]), sorted(bound[1]))
				
				already_proved.append(bound)
				vnew = TreeNode(bound, kmax, k, p)
			
			
		print(" ")
		print("Simulated bound", sum_of_norms(bound))
		print(" ")

			
		v = vnew
		
	# Report the terminal rollout state and the value that will be backpropagated.
	print("Iteration {z}".format(z = it),
              "Random bound:", sum_of_norms(v.data),
              "score =", reward(v.data, kinit, kmax, smax))
		
	return reward(v.data, kinit, kmax, smax)


def MCTS(root, kinit, kmax, smax, k, p, niter = 50000):
	# Run repeated selection/expansion, rollout and backpropagation passes, then
	# return the root child with the largest empirical mean reward.
	coeff = 1.0 # Exploration coefficient used in the UCB selection score.
	
	global it
	for it in range(niter):
		print(" ")
		print("Iteration", it + 1)
		print(" ")
		
		node = tree_policy(root) # Select a path and materialize one new edge.
		score = default_policy(node, kinit, kmax, smax, k, p) # Simulate to an action-free state.
		
		# Accumulate this rollout in every node from the root through the selected
		# or newly expanded node.
		for anc in node.ancestors:
			anc.score += score
			anc.nvisit += 1
			
	return best_child(root, 0.0)
	
	
def detached_step(node, kmax, k, p):
	# Store proof steps as detached snapshots so the exported step list does not
	# keep old MCTS trees alive through parent/ancestor/child references.
	step = TreeNode(node.data, kmax, k, p)
	step.transition = node.transition
	return step


def proof(root, kinit, kmax, smax, k, p):
	# Repeatedly use MCTS to commit one edge of the proof. Between searches,
	# detach the chosen state, collect the discarded tree,
	# convert factor seminorms to full norms, and absorb weaker terms. At the first
	# action-free state, classify the exponent reward and optionally rewrite a
	# successful terminal state using the requested target exponents.
	
	proof_complete = False
	proof_status = "incomplete"
	steps = [detached_step(root, kmax, k, p)]; node = root
	outer_it = 0
	while True:
		outer_it += 1
		nodes_before_mcts = TREE_NODES_CREATED

		oldnode = node
		newnode = MCTS(node, kinit, kmax, smax, k, p)
		nodes_after_mcts = TREE_NODES_CREATED
		steps.append(detached_step(newnode, kmax, k, p))
		
		node = TreeNode(newnode.data, kmax, k, p)
		node.transition = newnode.transition
		del newnode
		del oldnode
		
		node_data = acts.BoundSplittedByNorm(node.data)
		node_data = (sorted(node_data[0]), sorted(node_data[1]))
		
		if node_data != node.data:
			node = TreeNode(node_data, kmax, k, p)
			node.transition = "Bound seminorms by the corresponding norms"
			steps.append(node)
		
		node_data = acts.absorb_weaker(node.data)
		node_data = (sorted(node_data[0]), sorted(node_data[1]))
		
		if node_data != node.data:
			node = TreeNode(node_data, kmax, k, p)
			node.transition = "Absorb weaker terms"
			steps.append(node)
		
		
		print(" ")
		print(" ")
		print("Current step:", sum_of_norms(acts.absorb_weaker(node.data)))
		print(" ")
		print(" ")
		
		if node.isterminal:
			splitted = node.data[0]
			if abs(reward(node.data, kinit, kmax, smax) - 1.0) < 1e-15:
				print('Proof complete!')
				proof_status = "complete"
				
				spl = node.data[0]
				node_data = ([[((0, 0, 0), spl[i][0][1], spl[i][0][2], smax[spl[i][0][1]]), 
								((0, 0, 0), spl[i][1][1], spl[i][1][2], smax[spl[i][1][1]]),
								((0, 0, 0), spl[i][2][1], spl[i][2][2], smax[spl[i][2][1]])] \
								for i in range(len(splitted))],
							[]) # The successful state is displayed with the requested target exponents.
				if node_data != node.data:
					node = TreeNode(node_data, kmax, k, p)
					node.transition = "Rewrite the terminal bound in target norm form"
					steps.append(node)
					
			else:
				print('The inequality is probably false; the following is the best I could find:')
				proof_status = "best-effort"
			break


		
	return steps, proof_status



def _is_holder_splitted_term(term):
	# Holder creates a product of three separate Sobolev norms; nonsplit product
	# terms are rendered as a single norm around the whole product.
	return term.count("\\|_{") >= 3


def _wrap_sum_expression(expr, terms_per_line = 2):
	# Soft-wrap "a + b + c + ..." strings to keep generated TeX readable.
	# Holder-split products are wide enough that two of them should not share a
	# line in the generated PDF.
	terms = expr.split(" + ")
	if len(terms) <= terms_per_line and not any(_is_holder_splitted_term(term) for term in terms):
		return [expr]

	wrapped = []
	current_line = []
	for term in terms:
		if _is_holder_splitted_term(term):
			if current_line:
				wrapped.append(" + ".join(current_line))
				current_line = []
			wrapped.append(term)
		else:
			current_line.append(term)
			if len(current_line) >= terms_per_line:
				wrapped.append(" + ".join(current_line))
				current_line = []

	if current_line:
		wrapped.append(" + ".join(current_line))
	return wrapped


def proof_records_from_steps(steps):
	# Convert detached TreeNodes to the expression/annotation records consumed by
	# the TeX writer.
	return [{"expr": sum_of_norms(step.data), "transition": step.transition} for step in steps]


def write_proofs_tex(proofs, tex_path, title = "Tree Norm Proof", outcome_message = None):
	# Render one or more proof chains as an aligned LaTeX document. Long sums are
	# wrapped by term, each inequality carries its generating action as a note,
	# and all user-visible prose is escaped before writing ``tex_path``.
	def texify_expression(expr):
		return expr.replace("D^{", "\\partial^{")

	def latex_escape(text):
		repl = {
			"&": "\\&",
			"%": "\\%",
			"$": "\\$",
			"#": "\\#",
			"_": "\\_",
			"{": "\\{",
			"}": "\\}",
			"~": "\\textasciitilde{}",
			"^": "\\textasciicircum{}",
		}
		out = str(text)
		for k, v in repl.items():
			out = out.replace(k, v)
		return out

	def emit_wrapped_math(lines, expr, prefix = "", terms_per_line = 2, indent = "\\quad ", keep_open = True, note = None):
		expr = texify_expression(expr)
		wrapped = _wrap_sum_expression(expr, terms_per_line = terms_per_line)
		end = " \\\\" if (keep_open or len(wrapped) > 1) else ""
		note_tex = ""
		if note:
			note_tex = (
				" \\quad"
				"\\parbox[t]{0.32\\textwidth}{\\raggedright\\tiny("
				+ latex_escape(note)
				+ ")}"
			)
		lines.append("&" + prefix + wrapped[0] + note_tex + end)
		for cont in wrapped[1:]:
			lines.append("&" + indent + "+ " + cont + " \\\\")

	lines = []
	lines.append("\\documentclass[11pt]{article}")
	lines.append("\\usepackage{amsmath,amssymb,mathtools}")
	lines.append("\\usepackage[margin=1in]{geometry}")
	lines.append("\\begin{document}")
	lines.append("\\allowdisplaybreaks")
	lines.append("\\setlength{\\jot}{0.6em}")
	lines.append("\\small")
	lines.append("\\section*{" + title + "}")
	if outcome_message:
		lines.append("\\noindent " + latex_escape(outcome_message))
		lines.append("\\medskip")

	if not proofs:
		lines.append("No proof data available.")
	else:
		for proof in proofs:
			lines.append("\\begin{align*}")
			emit_wrapped_math(lines, proof[0]["expr"], prefix = "", terms_per_line = 2, indent = "\\quad ", keep_open = True, note = None)
			for j in range(1, len(proof)):
				is_last = (j == len(proof) - 1)
				emit_wrapped_math(
					lines,
					proof[j]["expr"],
					prefix = "\\lesssim ",
					terms_per_line = 2,
					indent = "\\quad ",
					keep_open = not is_last,
					note = proof[j]["transition"],
				)
			lines.append("\\end{align*}")

	lines.append("\\end{document}")

	with open(tex_path, "w") as f:
		f.write("\n".join(lines) + "\n")


def compile_tex_to_pdf(tex_path):
	# Run pdflatex beside the generated source and return a success flag plus the
	# PDF path or a short diagnostic; compiler output is intentionally suppressed.
	tex_dir = os.path.dirname(tex_path) or "."
	tex_file = os.path.basename(tex_path)
	pdf_path = os.path.splitext(tex_path)[0] + ".pdf"
	try:
		subprocess.run(
			["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_file],
			cwd = tex_dir,
			stdout = subprocess.DEVNULL,
			stderr = subprocess.DEVNULL,
			check = True
		)
		return True, pdf_path
	except FileNotFoundError:
		return False, "pdflatex not found"
	except subprocess.CalledProcessError:
		return False, "pdflatex compilation failed"
	
	        
	
	        

# Direct-execution configuration. The active ``sinit`` and per-function
# dictionaries below define the symbolic starting inequality, embedding ceilings
# and target exponents; later code runs the search, prints its chosen chain, and
# writes ``treeDBG_proof.tex`` plus a PDF when pdflatex is installed.


k = 1; p = 2; kmax = {'u': 1, 'v': 1, 'w': 1}; 
smax = {'u': 5, 'v': 5, 'w': 3}; 
kinit = {'u': 0, 'v': 0, 'w': 0}
sinit = ([[]], [[((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', k, p)]])



				
root = TreeNode(sinit, kmax, k, p)
steps, proof_status = proof(root, kinit, kmax, smax, k, p)


print(" ")
print(sum_of_norms(root.data))
for i in range(1, len(steps)):
	print("    \\lesssim {step}".format(step = sum_of_norms(steps[i].data)))
print(" ")

proof_title = "Tree Norm Proof"
outcome_message = None
if proof_status == "complete":
	proof_title = "Tree Norm Proof (Complete)"
	outcome_message = "Proof complete!"
elif proof_status == "best-effort":
	proof_title = "Tree Norm Proof (Best Bound Found)"
	outcome_message = "The inequality is probably false; the following is the best I could find:"


script_dir = os.path.dirname(os.path.abspath(__file__))
tex_path = os.path.join(script_dir, "sobolev_proof.tex")
write_proofs_tex([proof_records_from_steps(steps)], tex_path, title = proof_title, outcome_message = outcome_message)
ok, pdf_result = compile_tex_to_pdf(tex_path)

print("Wrote LaTeX proof to", tex_path)
if ok:
	print("Wrote PDF proof to", pdf_result)
else:
	print("PDF build skipped:", pdf_result)












	
	
	



	
