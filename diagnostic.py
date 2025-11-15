"""

TP arbres de décision

pour Q catégories : 
	étiquettes y dans {0, 1 ..., Q-1 }

"""
import numpy as np
import matplotlib.pyplot as plt



def categorie_majoritaire(y):
	"""
		Retourne la catégorie majoritaire parmie les étiquettes y
		ainsi que le taux d'erreurs de classification 
		si l'on affectait toutes les données à cette catégorie
	"""
	categorie = -1
	erreur = 0
	rouge = 0
	bleu = 0
	for element in y: 
		if element==1: 
			rouge+= 1
		else: 
			bleu +=1
	taille_total  = len(y) 
	if rouge > bleu :
		categorie = 1 
		erreur = bleu/taille_total
	else :
		categorie =0
		erreur = rouge/taille_total
	return (categorie, erreur)
	

def gini_index(y):
	"""
		Retourne l'index de Gini pour des données étiquetées par y
	"""
	Q = max(y) + 1
	
	g = 0
	
	
	# à compléter
	for i in range(Q):
		nb_i = np.sum(y==i)
		pi = nb_i/len(y)
		g += pi*(1-pi)
	
	return g 


def get_seuils(X, k):
	""" 
		Retourne la liste des seuils s à tester 
		pour couper la k-ème composante dans les données X
		
		s[i] = (X[i,k] - X[i+1,k] ) / 2
	"""
	Xsorted = np.sort(X[:,k])
	seuils = ( Xsorted[:-1] + Xsorted[1:] ) / 2
	seuils = np.delete (seuils, seuils == Xsorted[1:] )
	return seuils
	
	
def coupe(X, y, critere, foret_aleatoire=-1):
	""" 
		Calcule la meilleure coupe à partir des données X,y
		Retourne (k,s) avec k l'indice de la composante à couper
						 et s le seuil de coupe
						 
		critere : critère utilisé pour définir l'impureté ( "erreur" | "gini" )
		foret_aleatoire : paramètre p des forêts aleatoires
							(-1 pour un apprentissage classique) 
	"""
	m, d = X.shape # nombre, dimension des données
	composante_choisie = range(d)
	if foret_aleatoire != -1:
		composante_choisie = np.random.choice(d,foret_aleatoire, replace=False) #on tire p composants aléatoire (avec p = sqrt(d))

	coupe_k = 0
	coupe_s = 0
	
	impurete_min = np.inf
	for i in composante_choisie: #accès à chaque composant x_i de k 
		x_i = X[:,i]
		liste_seuil = get_seuils(X,i)
		for element in liste_seuil:
			Xgauche = x_i <= element
			Xdroite = x_i > element
			if critere == "erreur":

				categorieG,erreurG = categorie_majoritaire(y[Xgauche])
				categorieD,erreurD = categorie_majoritaire(y[Xdroite])
			if critere == "gini":
				erreurG = gini_index(y[Xgauche])
				erreurD = gini_index(y[Xdroite])
			impurete = len(y[Xgauche]) * erreurG + len(y[Xdroite]) * erreurD
			if impurete < impurete_min: 
				impurete_min = impurete
				coupe_k = i 
				coupe_s = element
	
	return (coupe_k,coupe_s)
	
class Noeud:
	"""
		Champs :
			self.profondeur : profondeur du noeud dans l'arbre (0 pour la racine)
			self.etiquette : étiquette associée aux données affectées au noeud 
			self.feuille : True/False  
			self.composante : indice k de la variable x_k à couper
			self.seuil : seuil s où couper x_k
			self.fils1 : noeud fils pour x_k <= s
			self.fils2 : noeud fils pour x_k > s
			
		Fonctions : 
			__init__ : constructeur => crée un noeud ou une feuille 
										en optimsant le choix de la coupe
			pred : fonction de prédiction
			__str__ : pour l'affichage
	"""
	def __init__(self, profondeur, X, y, tol, critere, foret_aleatoire=-1):
		"""
			profondeur : profondeur dans l'arbre
			X, y : données affectées au noeud pour l'apprentissage
			tol  : tolérance sur l'erreurcoupe(X,y)
 dans une feuille
			foret_aleatoire : choix de la méthode (-1 par défaut)
		
		"""
		majoritaire,erreur = categorie_majoritaire(y)
		self.profondeur = profondeur
		self.tol = tol 
	

		# à compléter pour remplir tous les champs... 
		#Cas où c'est une feuille 
		if (erreur < tol) : # On vérifie que l'erreur est sous le seuil de tolérance  
			self.feuille = True
			self.etiquette = majoritaire  
			self.composante = None
			self.seuil= None
			self.fils1 = None 
			self.fils2 = None 



		else :

			coupe_k , coupe_s  = coupe(X,y,critere, foret_aleatoire)

			self.feuille = False 
			self.etiquette = None 
			self.composante = coupe_k 
			self.seuil = coupe_s 
			Xgauche = X[:,coupe_k]<=coupe_s
			Xdroite = X[:,coupe_k]>coupe_s

			self.fils1 = Noeud(self.profondeur+1,X[Xgauche],y[Xgauche],self.tol,critere,foret_aleatoire) # les x à gauche de la coupe
			self.fils2 = Noeud(self.profondeur+1,X[Xdroite],y[Xdroite],self.tol,critere,foret_aleatoire) # les x à droite de la coupe


	def pred(self, x): 
		"""
			Pour une feuille : retourne l'étiquette de la feuille
			Pour un autre noeud : retourne la prédiction d'un des deux fils
		"""
		if self.feuille : 

			return self.etiquette	
		else : 
			if x[self.composante] <= self.seuil: 
				return self.fils1.pred(x)
			else :
				return self.fils2.pred(x)

	def __str__(self):
		""" 
			Affichage d'un arbre avec print(str(arbre))
		"""
		if self.feuille:
			return "-" * self.profondeur + "* feuille de catégorie " + str(self.etiquette) 
		else:
			return "-" * self.profondeur + "* coupe x_" + str(self.composante) + " <= " + str(self.seuil) + "\n" + str(self.fils1) + "\n" + str(self.fils2)
	
	
class Arbre:
	"""
		Champs :
			self.racine : noeud racine de l'arbre
			self.noms_vars : liste des noms des variables (composantes de x) pour l'affichage
			self.critere : critère utilisé pour optimiser les coupes ("erreur" | "gini")
			self.tol : tolérance sur l'erreur dans une feuille 
			
		Fonctions :
			__init__ : constructeur + lance l'apprentissage
			pred : fonction de prédiction, retourne f(x)
			__str__ : pour l'affichage
	"""
	def __init__(self, X, y, tol, critere, noms_vars=None, foret_aleatoire=- 1):		
		
		self.racine = Noeud(0, X, y, tol, critere, foret_aleatoire)
		self.noms_vars = noms_vars
		self.critere = critere
		self.tol = tol
		
	def pred(self, x):
		""" 
			Retourne ypred = f(x)
			si x est un point, ypred est une étiquette
			si x est une matrices de n points, ypred est un tableau d'étiquettes
		"""
		if x.ndim == 1:
			return self.racine.pred(x)
		else:
			ypred = np.zeros(x.shape[0], dtype=int)
			for i in range(x.shape[0]):
				ypred[i] = self.racine.pred(x[i,:])
			return ypred
		
	def __str__(self):
		"""
			Affichage avec print(str(arbre))
		"""
		s = str(self.racine)
		if self.noms_vars is not None:
			for i in range(len(noms_vars)-1,-1,-1):
				s = s.replace("x_" + str(i), self.noms_vars[i])
				
		return "Arbre (critere=" + self.critere + " ; tol = " + str(self.tol) + " ; nb de noeuds = " + str(s.count("*")) + ") \n"  + s
		




########## Foctions pour l'exercice 3 ##########		


def bootstrap(X,y):
	"""
		Retourne un nouveau jeu de données 
		de la même taill+e n par bootstrap de X, y
		, critere=critere, foret_aleatoire=foret_aleatoire
                  ^		
	"""
	n = len(y)
	
	# 1) générer une liste d'indices aléatoires entre 0 et n-1 
	indices = np.random.randint(0,n,n) #on tire n indices entre 0 et n-1 
	
	# 2) retourner les lignes de X et y correspondant à ces indices
	return X[indices,:], y[indices]
	
def bagging(X,y, B, tol, critere="erreur"):
	""" 
		Retourne un ensemble de B arbres 
		(une liste d'arbres)
		appris par bagging
	"""
	arbres = []
	for i in range(B):
		xb,yb = bootstrap(X,y)
		arbre_nouveau  = Arbre(xb,yb,tol,critere)
		arbres.append(arbre_nouveau)
	return arbres
	
def pred_ensemble(arbres, x):
	""" 
		Retourne f(x) pour f un ensemble d'arbres f_j
		
		avec f(x) = arrondi( z ) 
		et z = 1/B * sum_j f_j(x) 
	"""
	# initialisation de prédictions
	if x.ndim == 1:
		z = 0	# x est un seul point => une prédiction unique
	else:
		# x contient x.shape[0] points 
		#   => z est un vecteur de valeurs (une pour chaque point)
		z = np.zeros(x.shape[0])	
		
	# à compléter...
	for arbre in arbres:
		z += arbre.pred(x) #Somme des prédictions
	z = z/len(arbres) # Moyenne des prédictions 
	# Utiliser np.rint( ... ) pour arrondir à l'entier le plus proche	
	return np.rint(z)
							
def foret_aleatoire(X,y, B, tol, critere="erreur"):


	# p = nb de variables regardées à chaque coupe
	p = int(np.sqrt(X.shape[1]))
	
	arbres = []
	for i in range(B):
		xb,yb = bootstrap(X,y)
		arbre_nouveau  = Arbre(xb,yb,tol,critere,foret_aleatoire=p)
		arbres.append(arbre_nouveau)
	# à compléter...
	
	
	
	return arbres

########## fin des fonctions de l'exercice 3 ######


def erreur(arbre,x,y,type="arbre_unique"):
	"""
	calcule erreur empirique 
	"""
	#Cas où on a un arbre de decision unique
	if type == "arbre_unique":
		ypred = arbre.pred(x)
	else: # Cas du bagging et des forêts aléatoires
		ypred = pred_ensemble(arbre,x)
	return np.mean(ypred != y)


######### Programme principal ###########



def load_breastcancer():
	"""
	Diagnostic de tumeurs des poumons à partir d'images de biopsies 
	incluant des noyaux de cellules 
	
	Retourne Xapp, yapp, Xtest, ytest, noms_vars 
	où 
		yapp/ytest : 0 for benign; 1 for malign

		Xapp/Xtest: Ten real-valued features are computed for each cell nucleus:
		
		a) radius (mean of distances from center to points on the perimeter)
		b) texture (standard deviation of gray-scale values)
		c) perimeter
		d) area
		e) smoothness (local variation in radius lengths)
		f) compactness (perimeter^2 / area - 1.0)
		g) concavity (severity of concave portions of the contour)
		h) concave points (number of concave portions of the contour)
		i) symmetry 
		j) fractal dimension ("coastline approximation" - 1)
	"""
	data = np.load("breastcancer.npz", allow_pickle=True)
	return (data["Xtrain"] , data["ytrain"], data["Xtest"], data["ytest"], data["noms_vars"])

print("\n==== Diagnostic de cellules cancéreuses ====\n")


(Xapp, yapp, Xtest, ytest, noms_vars) = load_breastcancer()

tol = 0.05
# Arbre de décision
arbre = Arbre(Xapp, yapp, tol, critere="erreur",noms_vars=noms_vars)
print(str(arbre))
print("Erreur empirique sur l'apprentissage : ",erreur(arbre, Xapp, yapp))
print("Erreur empirique sur données de test : ",erreur(arbre, Xtest, ytest))


#Bagging
print("==== bagging ====")

B=10
arbres_bagging = bagging(Xapp, yapp, B, tol)
print("Erreur empirique sur l'apprentissage pour bagging: ",erreur(arbres_bagging, Xapp, yapp, type="bagging"))
print("Erreur empirique sur test pour bagging : ",erreur(arbres_bagging, Xtest, ytest, type="bagging"))

#Forêt aléatoire
print("==== foret_aleatoire ====")
foret = foret_aleatoire(Xapp, yapp, B, tol)
print("Erreur empirique sur l'apprentissage pour forêt aléatoire: ",erreur(foret, Xapp, yapp, type="foret_aleatoire"))
print("Erreur empirique sur test pour forêt aléatoire : ",erreur(foret, Xtest, ytest, type="foret_aleatoire"))
