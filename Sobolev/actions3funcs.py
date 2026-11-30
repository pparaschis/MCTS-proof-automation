from ast import literal_eval
import itertools
import math 
from sum_of_norms import sum_of_norms


# Primitive transformations for bounds on products of three functions.
#
# A state is ``(splitted, nonsplitted)``. A split term is a product of three
# factor norms, represented by three ``(derivative, function, k, p)`` tuples.
# An unsplit term contains one tuple
# ``(outer_derivative, d1, d2, d3, u1, u2, u3, k, p)`` and represents a
# W^{k,p} norm of the differentiated product of the three indicated factors.
# The sentinel ``[[]]`` denotes an empty component. The functions below apply
# individual analytic inequalities to this representation and canonicalize or
# simplify the resulting sums; numerical constants are deliberately omitted.


def is_strictly_stronger(x, y):
	# Test whether Sobolev norm ``x=(k,p)`` controls ``y`` in dimension three.
	# Higher derivative order wins; at equal order, the larger Lebesgue exponent
	# wins strictly. The exception clauses exclude exponent combinations at a
	# one- or two-derivative gap where the required embedding is unavailable.

	it_is = False
	
	ks = [x[0], y[0]]; ps = [x[1], y[1]]
	l = max(ks); k = min(ks)
	imax = ks.index(l); imin = ks.index(k)
	q = ps[imax]; p = ps[imin]
	
	if l > k:
		if x[0] == l: it_is = True
		
	else:
		q = max(ps); p = min(ps)
		if x[1] == q and y[1] < q: it_is = True
		
	# Exclude the one- and two-derivative borderline cases encoded by the model.
	if l == k + 1 and p >= 1.5 and q < 3*p/(p + 3): it_is = False
	if l == k + 1 and p == math.inf and q <= 3: it_is = False
	if l == k + 2 and p > 3 and q < 3*p/(2*p + 3): it_is = False
	if l == k + 2 and p == math.inf and q <= 1.5: it_is = False
	
	
	
	return it_is
	

	
def is_stronger(x, y):
	# Reflexive form of ``is_strictly_stronger``, used during absorption.
	return x == y or is_strictly_stronger(x, y)

	
def HolderExponent(p, q1, q2):
	'''Complete a three-factor Hölder triple.

	Return ``(q1, q2, q3)`` with ``1/q1 + 1/q2 + 1/q3 = 1/p``.
	Separate infinity cases avoid undefined arithmetic, and a tolerance maps a
	numerically zero reciprocal to infinity.
	'''
	
	
	'''
	if abs(q1 - p) < 1e-15 and q2 == math.inf: q3 = math.inf
	elif abs(q2 - p) < 1e-15 and q1 == math.inf: q3 = math.inf
	elif q1 == math.inf and q2 == math.inf: q3 = p
	else: 
		if abs(1.0/q1 + 1.0/q2 - 1.0/p) < 1e-15: q3 = math.inf
		else: q3 = p*q1*q2/(q1*q2 - p*q1 - p*q2)
	
	if p == math.inf: 
		q1 = math.inf; q2 = math.inf; q3 = math.inf
	'''
	
	if q1 == math.inf and q2 == math.inf: q3 = p
	elif q1 == math.inf and abs(q2 - p) < 1e-16: q3 = math.inf
	elif q1 == math.inf and q2 > p: q3 = q2*p/(q2 - p)
	elif abs(q1 - p) < 1e-16 and q2 == math.inf: q3 = math.inf
	elif q1 > p and q2 == math.inf: q3 = q1*p/(q1 - p)
	elif math.isclose(1.0/q1 + 1.0/q2, 1.0/p, rel_tol = 1e-12, abs_tol = 1e-12): q3 = math.inf
	else: q3 = p*q1*q2/(q1*q2 - p*q1 - p*q2)
	
	return q1, q2, q3
	
def RK(lebesgue,d):
	# Return the lower exponent used by one reverse Sobolev/Rellich step in
	# dimension ``d``. Finite p uses max(1, d*p/(p+d)); infinity is represented
	# by a value just above d so that a later embedding step reaches infinity.
	pstar = 1
	if lebesgue == math.inf: pstar = d + 0.3
	else: pstar = max(1, d*lebesgue/(lebesgue + d))
	
	return pstar


def sort_norm_factors(term):
	'''Canonicalize the commutative factor order of one term.

	Split factors are ordered by function, derivative and exponents. For an
	unsplit product only the three inner ``(derivative, function)`` pairs are
	reordered; its outer derivative and W^{k,p} data remain attached to the
	product as a whole.
	'''

	if term == []:
		return term

	first = term[0]

	# A four-field first factor identifies the split representation.
	if len(first) == 4 and isinstance(first[1], str):
		factors = sorted(term, key = lambda x: (x[1], x[0], x[2], x[3]))
		return factors

	# Otherwise unpack the single nine-field unsplit product tuple.
	data = term[0]
	outer_deriv = data[0]
	sobolev = data[7]
	lebesgue = data[8]
	factors = [(data[1], data[4]), (data[2], data[5]), (data[3], data[6])]
	factors = sorted(factors, key = lambda x: (x[1], x[0]))

	return [((outer_deriv,
			  factors[0][0], factors[1][0], factors[2][0],
			  factors[0][1], factors[1][1], factors[2][1],
			  sobolev, lebesgue))]


def sort_norms(norms):
	'''Canonicalize every term in both state components.

	The component sentinels and the order of summands are preserved.
	'''

	splitted = norms[0]
	nonsplitted = norms[1]

	if splitted != [[]]:
		splitted = [sort_norm_factors(term) for term in splitted]

	if nonsplitted != [[]]:
		nonsplitted = [sort_norm_factors(term) for term in nonsplitted]

	return (splitted, nonsplitted)
	
	
def seminorms(norms, i):
	'''Expand unsplit summand ``i`` into its derivative seminorms.

	The three nested indices enumerate every multi-index of total order at most
	the term's Sobolev order, add it to the outer product derivative, and set that
	order to zero. The selected summand is replaced by all generated summands;
	split terms and all other unsplit terms pass through unchanged.
	'''
	
	
	splitted = norms[0]; nonsplitted = norms[1]
	
	if nonsplitted == [[]]: return norms
	
	subnorms = nonsplitted[i][0]
	deriv = subnorms[0]; deriv1 = subnorms[1]; deriv2 = subnorms[2]; deriv3 = subnorms[3]
	u1 = subnorms[4]; u2 = subnorms[5]; u3 = subnorms[6]
	sobolev = subnorms[7]; lebesgue = subnorms[8]
	
	expansion = []
	for m in range(sobolev + 1):
		for j in range(sobolev - m + 1):
			for n in range(sobolev - m - j + 1):
				# Add every multi-index of total order at most ``sobolev``.
				expansion.append([((m + deriv[0], j + deriv[1], n + deriv[2]),
									deriv1, deriv2, deriv3, u1, u2, u3, 0, lebesgue)]) 
									
	nonsplitted_new = nonsplitted[0:i] + expansion + nonsplitted[i+1:len(nonsplitted)]

	newnorms = (splitted, nonsplitted_new)
	
	return newnorms
	

def embed(norms, i0, i, j):
	'''Apply one reverse encoding of a three-dimensional Sobolev embedding.

	``i0`` selects split (0) or unsplit (1) storage, ``i`` selects the summand,
	and ``j`` selects one of the three factors for split terms. The chosen norm
	has k increased by one and p replaced by ``RK(p, 3)``; unsplit product data
	and all unselected factors are retained.
	'''
	
	splitted = norms[0]; nonsplitted = norms[1]
	if i0 == 0: # Select and update one factor of an already split product.
	
		# Unpack all three factors so exactly one can be replaced.
		subnorms = splitted[i]
		deriv1 = subnorms[0][0]; u1 = subnorms[0][1]; sobolev1 = subnorms[0][2]; lebesgue1 = subnorms[0][3]
		deriv2 = subnorms[1][0]; u2 = subnorms[1][1]; sobolev2 = subnorms[1][2]; lebesgue2 = subnorms[1][3]
		deriv3 = subnorms[2][0]; u3 = subnorms[2][1]; sobolev3 = subnorms[2][2]; lebesgue3 = subnorms[2][3]
		
		
		if j == 0:
			pstar = RK(lebesgue1, 3); kstar = sobolev1 + 1
			embedded = [[(deriv1, u1, kstar, pstar),
						 (deriv2, u2, sobolev2, lebesgue2),
						 (deriv3, u3, sobolev3, lebesgue3)]]
						 
		elif j == 1:
			pstar = RK(lebesgue2, 3); kstar = sobolev2 + 1
			embedded = [[(deriv1, u1, sobolev1, lebesgue1),
						 (deriv2, u2, kstar, pstar),
						 (deriv3, u3, sobolev3, lebesgue3)]]
			
		else:
			pstar = RK(lebesgue3, 3); kstar = sobolev3 + 1
			embedded = [[(deriv1, u1, sobolev1, lebesgue1),
						 (deriv2, u2, sobolev2, lebesgue2),
						 (deriv3, u3, kstar, pstar)]]
						 
		splitted = splitted[0:i] + embedded + splitted[i+1:len(splitted)]
			
	else: # Update the Sobolev data attached to the entire unsplit product.
	
		# Preserve the outer and factor derivatives while changing only (k,p).
		subnorms = nonsplitted[i][0]
		deriv = subnorms[0]; deriv1 = subnorms[1]; deriv2 = subnorms[2]; deriv3 = subnorms[3]
		u1 = subnorms[4]; u2 = subnorms[5]; u3 = subnorms[6]
		sobolev = subnorms[7]; lebesgue = subnorms[8]
		pstar = RK(lebesgue, 3); kstar = sobolev + 1
		
		embedded = [[(deriv, deriv1, deriv2, deriv3, u1, u2, u3, kstar, pstar)]]
		nonsplitted = nonsplitted[0:i] + embedded + nonsplitted[i+1:len(nonsplitted)]
		
	
	return (splitted, nonsplitted)
	
	
	
def Holder(norms, i, t1, t2):
	'''Apply three-factor Hölder to unsplit summand ``i``.

	``t1`` and ``t2`` determine ``t3`` through ``HolderExponent``. The product
	norm is removed from the unsplit component and a product of three zero-order
	Sobolev norms, carrying the factors' existing derivatives, is appended to the
	split component.
	'''
	
	splitted = norms[0]; nonsplitted = norms[1]
	if splitted == [[]]: splitted.remove([])
	
	subnorms = nonsplitted[i][0]
	deriv = subnorms[0]; deriv1 = subnorms[1]; deriv2 = subnorms[2]; deriv3 = subnorms[3]
	u1 = subnorms[4]; u2 = subnorms[5]; u3 = subnorms[6]
	sobolev = subnorms[7]; lebesgue = subnorms[8]
	t1, t2, t3 = HolderExponent(lebesgue, t1, t2)

	split = [[(deriv1, u1, 0, t1), (deriv2, u2, 0, t2), (deriv3, u3, 0, t3)]]
	splitted = splitted + split

	

	return (splitted, nonsplitted[0:i] + nonsplitted[i+1:len(nonsplitted)])
	
	

def Leibniz(norms, i):
	'''Expand the outer derivative of unsplit summand ``i`` by Leibniz's rule.

	The six loops enumerate every coordinatewise allocation of the outer
	multi-index among the three factors. Each generated product has zero outer
	derivative and preserves the original W^{k,p} data.
	'''

	
	splitted = norms[0]; nonsplitted = norms[1]
	subnorms = nonsplitted[i][0]
	deriv = subnorms[0]; deriv1 = subnorms[1]; deriv2 = subnorms[2]; deriv3 = subnorms[3]
	u1 = subnorms[4]; u2 = subnorms[5]; u3 = subnorms[6]
	sobolev = subnorms[7]; lebesgue = subnorms[8]
	

	
	leibniz = []
	
	# Allocate each coordinate of the outer derivative first between factors
	# 1+2 and factor 3, then between factors 1 and 2.
	
	for ik in range(deriv[0] + 1):
		for jk in range(deriv[1] + 1):
			for kk in range(deriv[2] + 1):
				for il in range(ik + 1):
					for jl in range(jk + 1):
						for kl in range(kk + 1):
						
							neword1 = (deriv1[0] + il, deriv1[1] + jl, deriv1[2] + kl)
							neword2 = (deriv2[0] + ik - il, deriv2[1] + jk - jl, deriv2[2] + kk - kl)
							neword3 = (deriv3[0] + deriv[0] - ik, deriv3[1] + deriv[1] - jk, deriv3[2] + deriv[2] - kk)
										
							leibniz.append([((0, 0, 0), neword1, neword2, neword3, u1, u2, u3, sobolev, lebesgue)])
			
	newnorms = (splitted, nonsplitted[0:i] + leibniz + nonsplitted[i+1:len(nonsplitted)])

	return newnorms
	
	
	
	
def absorb_weaker(norms):
	'''Strengthen and deduplicate a sum of bounds.

	Unsplit terms are grouped by identical derivative/function data and their
	``(k, p)`` pair is replaced by any stronger comparable pair found in that
	group. Split factors are treated slotwise across all products sharing the
	same ``(derivative, function)`` key. ``eliminate`` then removes exact
	duplicates created by these replacements.
	'''
	
	splitted, nonsplitted = sort_norms(norms)

	# Only terms with identical product and derivative structure can absorb one
	# another; group on those seven fields before comparing Sobolev exponents.
	
	if nonsplitted == [[]]: nonspl_new = [[]]
	else:
		sortnspl = sorted(nonsplitted, key = lambda x: (x[0][0], x[0][1], x[0][2], x[0][3], x[0][4], x[0][5], x[0][6]))
		groupnspl = [list(g) for _, g in itertools.groupby(sortnspl, key = lambda x: (x[0][0], x[0][1], x[0][2], x[0][3], x[0][4], x[0][5], x[0][6]))]
		
		nonspl_new = []
		for group in groupnspl:
			exps = [(sbg[0][7], sbg[0][8]) for sbg in group] 
			deriv = group[0][0][0]; derivu = group[0][0][1]; derivv = group[0][0][2]; derivw = group[0][0][3]
			u = group[0][0][4]; v = group[0][0][5]; w = group[0][0][6]
			
			for term in group:
				exp = (term[0][7], term[0][8])
				for candidate in exps:
					if is_stronger(candidate, exp):
						exp = candidate
				normprod = [(deriv, derivu, derivv, derivw, u, v, w, exp[0], exp[1])]
				nonspl_new.append(normprod)
	
	
	if splitted == [[]]: split_new = splitted
	else:
		# Collect all candidate (k,p) pairs for every derivative/function key, then
		# rebuild each product with the strongest comparable candidate available.
		strongest = {}
		for term in splitted:
			for factor in term:
				key = (factor[0], factor[1])
				exp = (factor[2], factor[3])
				if key not in strongest:
					strongest[key] = [exp]
				else:
					strongest[key].append(exp)
		
		split_new = []
		for term in splitted:
			normprod = []
			for factor in term:
				key = (factor[0], factor[1])
				exp = (factor[2], factor[3])
				for candidate in strongest[key]:
					if is_stronger(candidate, exp):
						exp = candidate
				normprod.append((factor[0], factor[1], exp[0], exp[1]))
			split_new.append(normprod)
	
	
	norms = (split_new, nonspl_new)
	norms = eliminate(norms)
	
	return norms
			
			
			
			
def eliminate(norms):
	'''Remove exact duplicate summands from both state components.

	Factor order is canonicalized first, then each component is sorted and
	adjacent equal terms are collapsed with ``groupby``. Products differing only
	by factor permutation are therefore treated as identical.
	'''
	
	splitted, nonsplitted = sort_norms(norms)
	
	splitted.sort()
	splitted = list(splitted for splitted,_ in itertools.groupby(splitted))
	
	nonsplitted.sort()
	nonsplitted = list(nonsplitted for nonsplitted,_ in itertools.groupby(nonsplitted))
	
	norms = (splitted, nonsplitted)
	return norms
	



def BoundSplittedByNorm(norms):
	# Replace every differentiated factor seminorm in split products by the full
	# Sobolev norm that controls it: move the total derivative order into k and
	# reset the explicit derivative multi-index to zero. Unsplit terms are not
	# changed, and the empty split sentinel is preserved.
	splitted = norms[0]; nonsplitted = norms[1]
	
	split_new = []
	for term in splitted:
		if term != []:
			new_term = []
			for j in range(3):
				term0 = term[j][0]; term2 = term[j][2]
				if term0 != (0, 0, 0):
					term2 += sum(term0)
					term0 = (0, 0, 0)
				new_term.append((term0, term[j][1], term2, term[j][3]))
			split_new.append(new_term)
			
		else: split_new = [[]]
		
	splitted = split_new
	
	norms = (splitted, nonsplitted)
	return norms
	
	
	
	
	
	
if __name__ == "__main__":

	# Direct-execution examples exercise every transformation and print each
	# symbolic bound before and after the selected operation.
	
	print("Testing the actions:")
	print(" ")
	
	
	# Seminorm expansion example.
	
	norms = ([[((0, 0, 0), 'u1', 2, 3), ((2, 0, 0), 'v1', 4, 2), ((2, 0, 1), 'w1', 4, 2)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'u', 1, 6)]],
			  
	         [[((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u1', 'v1', 'w1', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Expansion:", sum_of_norms(seminorms(norms, 1)))
	print(" ")
	
	
	
	
	# Sobolev/Rellich embedding example.
	
	norms = ([[((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)]],
			  
	         [[((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Embedding:", sum_of_norms(embed(norms, 0, 1, 2)))
	print(" ")
	
	
	
	
	# Three-factor Hölder example.
	
	          
	norms = ([[((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)]],
			  
	         [[((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)],
	          [((0, 0, 0), (0, 1, 0), (3, 0, 1), (1, 4, 1), 'u', 'v', 'w', 0, 2)],
	          [((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((0, 0, 0), (1, 1, 0), (0, 0, 0), (0, 8, 0), 'u', 'v', 'w', 0, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Hölder:", sum_of_norms(Holder(norms, 0, 3.1, 93)))
	print(" ")
	
	
	
	# Three-factor Leibniz expansion example.
	
	norms = ([[((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)]],
			  
	         [[((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Leibniz:", sum_of_norms(Leibniz(norms, 0)))
	print(" ")
	
	
	
	
	# Conversion of differentiated split factors to full norms.
	
	norms = ([[((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)]],
			  
	         [[((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)],
	          [((0, 0, 0), (0, 1, 0), (3, 0, 1), (1, 4, 1), 'u', 'v', 'w', 0, 2)],
	          [((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((0, 0, 0), (1, 1, 0), (0, 0, 0), (0, 8, 0), 'u', 'v', 'w', 0, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Bound by norm:", sum_of_norms(BoundSplittedByNorm(norms)))
	print(" ")
	
	
	
	
	
	# Exact duplicate elimination, including factor permutations.
	
	norms = ([[((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)],
			  [((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16)],
			  [((0, 0, 0), 'g', 1, 6), ((1, 6, 1), 'f', 0, math.inf), ((0, 0, 0), 'z', 1, 16)],
			  [((0, 0, 0), 'u', 2, 3), ((2, 0, 0), 'v', 4, 2), ((1, 0, 0), 'w', 2, 4)],
			  [((0, 0, 0), 'g', 1, 6), ((0, 0, 0), 'z', 1, 16), ((1, 6, 1), 'f', 0, math.inf)]],
			  
	         [[((0, 0, 0), (0, 0, 0), (3, 0, 1), (1, 4, 1), 'u', 'v', 'w', 0, 2)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)],
	          [((0, 0, 0), (0, 0, 0), (3, 0, 1), (1, 4, 1), 'u', 'v', 'w', 0, 2)],
	          [((1, 1, 1), (4, 2, 0), (2, 0, 1), (0, 0, 1), 'h', 'g', 'f', 2, 7)],
	          [((0, 0, 0), (1, 4, 1), (3, 0, 1), (0, 0, 0), 'w', 'v', 'u', 0, 2)],
	          [((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 3)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), 'f', 'g', 'h', 2, 7)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("eliminated:", sum_of_norms(eliminate(norms)))
	print(" ")
	
	
	
	
	# Absorption of comparable weaker terms.
	
	norms = ([[((0, 0, 0), 'u', 1, 1), ((2, 0, 0), 'v', 4, 2), ((0, 0, 0), 'w', 1, 2)],
			  [((0, 0, 0), 'u', 0, 1), ((2, 0, 0), 'v', 3, math.inf), ((0, 0, 0), 'w', 0, 5)],
			  [((0, 0, 0), 'u', 0, 1.51), ((2, 0, 0), 'v', 5, 12/7), ((0, 0, 1), 'w', 0, 4)],
			  [((0, 0, 0), 'u', 0, 1), ((2, 0, 0), 'v', 3, 6), ((0, 0, 0), 'w', 0, 6)],
			  [((0, 0, 0), 'f', 0, 1), ((2, 0, 0), 'v', 3, 2), ((0, 0, 0), 'w', 0, 7.5)]],
			  
	         [[((1, 1, 1), (0, 0, 1), (2, 0, 1), (0, 1, 0), 'u', 'v', 'w', 2, 4)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (0, 1, 0), 'u', 'v', 'w', 3, 12/7)],
	          [((1, 1, 1), (0, 0, 1), (2, 0, 1), (0, 1, 0), 'u', 'v', 'w', 2, 6)],
	          [((0, 0, 1), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'u', 'v', 0, 2)],
	          [((0, 0, 1), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'v', 'u', 'u', 1, 2)],
	          [((2, 3, 4), (0, 0, 0), (1, 1, 1), (0, 0, 0), 'f', 'g', 'g', 0, 6)],
	          [((2, 3, 4), (0, 0, 0), (0, 0, 0), (1, 1, 1), 'g', 'f', 'g', 0, 6)]])
	          
	norms = ([[((0, 0, 0), 'u', 2, 5), ((0, 6, 2), 'v', 3, math.inf), ((0, 0, 0), 'z', 0, math.inf)],
			  [((0, 0, 0), 'u', 3, 15/8), ((0, 6, 2), 'v', 5, 3), ((0, 0, 0), 'z', 3, 2)],
			  [((0, 0, 0), 'u', 2, 6), ((0, 6, 2), 'v', 6, 2), ((0, 1, 3), 'g', 0, 2)],
			  [((0, 0, 0), 'f', 0, 2), ((1, 0, 0), 'g', 2, 2), ((1, 1, 1), 'f', 0, 4)],
			  [((1, 0, 0), 'g', 2, 2), ((0, 0, 0), 'f', 0, 2), ((1, 1, 1), 'f', 0, 4)],
			  [((1, 1, 1), 'f', 1, 1), ((1, 0, 0), 'g', 2, 2), ((0, 0, 0), 'f', 1, 2)],
			  [((0, 0, 0), 'u', 0, 6), ((1, 1, 1), 'f', 2, 2), ((0, 0, 0), 'f', 0, 2)]],
			  
	         [[((0, 1, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 1, 2)],
	          [((0, 1, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'u', 'v', 'w', 0, 4)],
	          [((0, 0, 0), (0, 0, 0), (0, 1, 1), (0, 0, 0), 'u', 'f', 'u', 0, 2)],
	          [((0, 1, 2), (0, 0, 0), (0, 0, 0), (0, 0, 0), 'w', 'v', 'u', 1, 1)],
	          [((0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 1, 1), 'u', 'u', 'f', 1, 2)],
	          [((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 1), 'u', 'v', 'w', 0, 1)],
	          [((1, 1, 1), (0, 1, 0), (1, 0, 0), (0, 0, 1), 'v', 'u', 'w', 0, 4)]])
	
	print("Original:", sum_of_norms(norms))
	print(" ")
	
	print("Simplified:", sum_of_norms(absorb_weaker(norms)))
	print(" ")
	
	
	
	
