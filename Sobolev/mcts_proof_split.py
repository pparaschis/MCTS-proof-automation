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


# Per-summand Monte Carlo proof search for analytic bounds on three-factor
# products. It uses the same state encoding and four transformations as
# ``mcts_proof_new`` but first separates every summand into an independent state,
# searches each one in isolation, and finally combines their terminal bounds in
# the generated TeX document. This prevents MCTS statistics and simplification
# choices for one summand from affecting the search path for another.




# Process and search-wide data used for memory reporting, node-allocation
# diagnostics, the discrete Holder exponent grid, and cached admissible pairs.

TREE_NODES_CREATED = 0
TRANGE = tuple(33 / k for k in range(1, 34)) + (math.inf,)
HOLDER_PAIR_CACHE = {}

def abst(x): return (abs(x[0]), abs(x[1]), abs(x[2]))



def holder_pairs(leb, p):
	# Enumerate cached (t1,t2) choices whose reciprocal sum leaves a nonnegative
	# reciprocal for the third Holder exponent at output exponent ``leb``. ``p``
	# is accepted by the interface but is not used by the active calculation.
	pairs = HOLDER_PAIR_CACHE.get(leb)
	
	'''
	DUAL = tuple([p0*q1*q2/(q1*q2 - p0*q1 - p0*q2) for q1 in TRANGE \
				for q2 in TRANGE for p0 in TRANGE \
				if q1*q2 >= q1*q2 - p0*q1 - p0*q2 \
				and q1*q2 - p0*q1 - p0*q2 > 0])
	TRANG = set(TRANGE + DUAL)
	'''
	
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
	# Compact union of per-term Holder actions supporting uniform random sampling
	# without constructing an additional flattened list.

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
	# One proof state plus its MCTS statistics. Construction derives the legal
	# seminorm, embedding, Holder and Leibniz domains from the tuple fields and
	# per-function ``kmax`` ceilings. ``isterminal`` means all action domains are
	# empty; target-exponent success is assessed later by ``reward``.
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
					holder_entries.append((i, holder_pairs(leb_nspl[i], p)))
		holdr_domain = HolderDomain(holder_entries)


		self.actions = {acts.seminorms: smnrm_domain,
						acts.embed: embed_domain,
						acts.Holder: holdr_domain,
						acts.Leibniz: leibniz_domain}
						
		self.visited_actions = {acts.seminorms: set(),
								acts.embed: set(),
								acts.Holder: set(),
								acts.Leibniz: set()}
								

        			
		# Record per-summand attainment of all three ``kmax`` ceilings as a
		# diagnostic distinct from the action-exhaustion terminal flag.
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
			
			
					

        						
    

	# Link a successor and cache its full path for direct backpropagation.
	def add_child(self, child):
		self.children.append(child)
		self.nchildren += 1
		child.ancestors = [anc for anc in self.ancestors] + child.ancestors
		child.parents = self



def sigmoid(t, s):
	# Piecewise-linear threshold from zero at s to one at s+0.1; infinity maps to
	# one. NumPy operations also allow array inputs.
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
	# Equally weight all split factors, compare their Lebesgue exponents with the
	# function-specific targets in ``smax``, and return one minus the mean
	# threshold value.
	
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
	# Produce a one-based, human-readable annotation for a transformation edge.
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
	# Test whether every action in all four domains has a materialized child.
	lemmas = [acts.seminorms, acts.embed, acts.Holder, acts.Leibniz]
	
	for lemma in lemmas:
		if lemma == acts.Holder:
			if len(v.actions[lemma]) != len(v.visited_actions[lemma]):
				return False
		elif v.actions[lemma] != v.visited_actions[lemma]:
			return False

	return True
	
	
	
def expand(v, kinit, kmax, smax, k, p): 
	# Pick a lemma with unvisited actions, apply one action, simplify and sort the
	# bound, label the edge, and attach the new TreeNode. Holder samples from its
	# compact domain; the remaining lemmas choose from explicit set differences.
	lemmas = [acts.seminorms, acts.embed, acts.Holder, acts.Leibniz]
	expandable = []
	
	# Retain only lemma domains with at least one unvisited action.
	for lemma in lemmas:
		if lemma == acts.Holder:
			if len(v.actions[lemma]) != len(v.visited_actions[lemma]):
				expandable.append((lemma, v.actions[lemma]))
		else:
			unvisited = v.actions[lemma] - v.visited_actions[lemma]
			if unvisited:
				expandable.append((lemma, unvisited))
	
	# Nothing new can be materialized from this node.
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
	# Expand the first node on the UCB-selected path that has an unvisited action;
	# otherwise descend until an action-free state is reached.

	vnew = v

	while not vnew.isterminal:
	

		if fully_expanded(vnew) == False: return expand(vnew, kinit, kmax, smax, k, p)

		else: vnew = best_child(vnew, 1.0)


		

	return vnew



# Simulate random legal transformations from the selected node to an action-free
# state, normalizing after each step, then return its exponent-based reward.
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
		
	# Report the terminal rollout and the value sent to backpropagation.
	print("Iteration {z}".format(z = it),
              "Random bound:", sum_of_norms(v.data),
              "score =", reward(v.data, kinit, kmax, smax))
		
	return reward(v.data, kinit, kmax, smax)


def MCTS(root, kinit, kmax, smax, k, p, niter = 1000):
	# Run selection/expansion, rollout and backpropagation repeatedly, then commit
	# to the root child with the best empirical mean.
	coeff = 1.0 # Exploration coefficient used by UCB during tree selection.
	
	global it
	for it in range(niter):
		print(" ")
		print("Iteration", it + 1)
		print(" ")
		
		node = tree_policy(root) # Select a path and materialize one new edge.
		score = default_policy(node, kinit, kmax, smax, k, p) # Simulate to an action-free state.
		
		# Backpropagate the rollout score to every node on the selected path,
		# including the expanded node itself and the original root.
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


def _proof_single(root, kinit, kmax, smax, k, p):
	# Build the proof for one summand by repeatedly committing an MCTS edge,
	# discarding the old search tree, simplifying the chosen bound, and stopping
	# when no transformation remains. Return detached proof steps and a status.
	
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
							[]) # Display a successful state with the requested target exponents.
				if node_data != node.data:
					node = TreeNode(node_data, kmax, k, p)
					node.transition = "Rewrite the terminal bound in target norm form"
					steps.append(node)
					
			else:
				print('The inequality is probably false; the following is the best I could find:')
				proof_status = "best-effort"
			break


		
	return steps, proof_status


def _single_term_states(data):
	"""Return one canonical search state for each summand in ``data``.

	The first component contains Holder-split terms and the second component
	contains product norms which have not yet been split.  Keeping their
	components separate is important: a one-term search must see exactly the
	state it would have received had the original input contained only that term.
	"""
	splitted, nonsplitted = data
	states = []
	if splitted != [[]]:
		states.extend(([term], [[]]) for term in splitted)
	if nonsplitted != [[]]:
		states.extend(([[]], [term]) for term in nonsplitted)
	return states


def proof(root, kinit, kmax, smax, k, p):
	"""Prove each summand independently, then return all individual proofs.

	Each returned entry is the same sequence of steps formerly returned by this
	function for a single MCTS run.  Consequently, MCTS never compares or
	modifies alternatives belonging to different summands.
	"""
	term_states = _single_term_states(root.data)
	if not term_states:
		return [], "incomplete"

	proofs = []
	statuses = []
	for i, term_state in enumerate(term_states, start = 1):
		print("Proving term {i} of {n}".format(i = i, n = len(term_states)))
		term_root = TreeNode(term_state, kmax, k, p)
		steps, status = _proof_single(term_root, kinit, kmax, smax, k, p)
		proofs.append(steps)
		statuses.append(status)
		# The MCTS tree for this term is no longer needed before searching the
		# next term; only detached snapshots in ``steps`` are retained.
		del term_root
		gc.collect()

	if all(status == "complete" for status in statuses):
		proof_status = "complete"
	elif any(status == "best-effort" for status in statuses):
		proof_status = "best-effort"
	else:
		proof_status = "incomplete"
	return proofs, proof_status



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
	# Convert TreeNode snapshots into expression/transition records for TeX.
	return [{"expr": sum_of_norms(step.data), "transition": step.transition} for step in steps]


def write_proofs_tex(proofs, tex_path, title = "Tree Norm Proof", outcome_message = None,
					 combination = None):
	# Render each summand's inequality chain separately and, when supplied, append
	# the combined original-to-final bound. Wide sums are wrapped and transition
	# labels are escaped and printed beside the corresponding inequalities.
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
		for proof_number, proof in enumerate(proofs, start = 1):
			if len(proofs) > 1:
				lines.append("\\subsection*{Proof for term " + str(proof_number) + "}")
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

		if combination is not None:
			original_expr, upper_bound_expr = combination
			lines.append("\\noindent Combining the above, we have")
			lines.append("\\begin{align*}")
			emit_wrapped_math(lines, original_expr, prefix = "", terms_per_line = 1,
						  indent = "\\quad ", keep_open = True)
			emit_wrapped_math(lines, upper_bound_expr, prefix = "\\lesssim ", terms_per_line = 1,
						  indent = "\\quad ", keep_open = False)
			lines.append("\\end{align*}")

	lines.append("\\end{document}")

	with open(tex_path, "w") as f:
		f.write("\n".join(lines) + "\n")


def compile_tex_to_pdf(tex_path):
	# Compile in the TeX file's directory and return either its PDF path or a
	# concise missing-compiler/compilation-failure diagnostic.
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
	
	        
	
	        

# Direct-execution configuration. The active symbolic sum and per-function
# regularity dictionaries below are split into one search per summand; the
# resulting chains and their combined final bound are printed and exported.


k = 0; p = 1



kmax = {'u': 1, 'v': 1, 'w': 1, 'f': 1, 'g': 1, 'h': 1}; 
smax = {'u': 3, 'v': 3, 'w': 3, 'f': 3, 'g': 3, 'h': 3}; 
kinit = {'u': 0, 'v': 1, 'w': 0, 'f': 0, 'g': 1, 'h': 1}
sinit = ([[]], [[((0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0), 'u', 'v', 'w', k, p)],
				[((0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 1, 0), 'f', 'g', 'h', k, p)],
				[((0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1), 'u', 'w', 'f', k, p)],
				[((0, 0, 0), (1, 0, 0), (0, 0, 0), (0, 0, 1), 'v', 'h', 'g', k, p)]])

				
		
E = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

U = ['u_1', 'u_2', 'u_3']
V = ['v_1', 'v_2', 'v_3']
W = ['w_1', 'w_2', 'w_3']

B = ['B_1', 'B_2', 'B_3']
C = ['C_1', 'C_2', 'C_3']
D = ['D_1', 'D_2', 'D_3']

convection = [[((0, 0, 0), (0, 0, 0), E[j], (0, 0, 0), U[j], V[i], W[i], k, p)] \
			for i in range(3) for j in range(3)]
			
curl1 = [[((0, 0, 0), E[j], (0, 0, 0), (0, 0, 0), C[i], B[j], W[i], k, p)] \
			for i in range(3) for j in range(3) if j != i]
			
curl2 = [[((0, 0, 0), E[j], (0, 0, 0), (0, 0, 0), D[i], B[j], V[i], k, p)] \
			for i in range(3) for j in range(3) if j != i]
			
curl3 = [[((0, 0, 0), E[i], (0, 0, 0), (0, 0, 0), C[j], B[j], W[i], k, p)] \
			for i in range(3) for j in range(3) if j != i]
			
curl4 = [[((0, 0, 0), E[i], (0, 0, 0), (0, 0, 0), D[j], B[j], V[i], k, p)] \
			for i in range(3) for j in range(3) if j != i]
			
sinit = ([[]], convection + curl1 + curl2 + curl3 + curl4)


kinit = {'u_1': 1, 'u_2': 1, 'u_3': 1,
		'v_1': 1, 'v_2': 1, 'v_3': 1,
		'w_1': 1, 'w_2': 1, 'w_3': 1,
		'B_1': 1, 'B_2': 1, 'B_3': 1,
		'C_1': 1, 'C_2': 1, 'C_3': 1,
		'D_1': 1, 'D_2': 1, 'D_3': 1}


kmax = {'u_1': 1, 'u_2': 1, 'u_3': 1,
		'v_1': 1, 'v_2': 1, 'v_3': 1,
		'w_1': 1, 'w_2': 1, 'w_3': 1,
		'B_1': 1, 'B_2': 1, 'B_3': 1,
		'C_1': 1, 'C_2': 1, 'C_3': 1,
		'D_1': 1, 'D_2': 1, 'D_3': 1}
		
smax = {'u_1': 2, 'u_2': 2, 'u_3': 2,
		'v_1': 2, 'v_2': 2, 'v_3': 2,
		'w_1': 2, 'w_2': 2, 'w_3': 2,
		'B_1': 2, 'B_2': 2, 'B_3': 2,
		'C_1': 2, 'C_2': 2, 'C_3': 2,
		'D_1': 2, 'D_2': 2, 'D_3': 2}


				
root = TreeNode(sinit, kmax, k, p)
original_expression = sum_of_norms(root.data)

t1 = time.time()
proofs, proof_status = proof(root, kinit, kmax, smax, k, p)
t2 = time.time()

print(t2 - t1); input()


print(" ")
print(original_expression)
for term_number, steps in enumerate(proofs, start = 1):
	print("Term {i}:".format(i = term_number))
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
tex_path = os.path.join(script_dir, "MHDproof.tex")
final_upper_bound = " + ".join(sum_of_norms(steps[-1].data) for steps in proofs)
write_proofs_tex(
	[proof_records_from_steps(steps) for steps in proofs],
	tex_path,
	title = proof_title,
	outcome_message = outcome_message,
	combination = (original_expression, final_upper_bound),
)
ok, pdf_result = compile_tex_to_pdf(tex_path)

print("Wrote LaTeX proof to", tex_path)
if ok:
	print("Wrote PDF proof to", pdf_result)
else:
	print("PDF build skipped:", pdf_result)












	
	
	



	
