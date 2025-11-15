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
	for element in y: #On parcourt les étiquettes pour compter le nombre de rouge et de bleu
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
	for i in range(Q): #Formule de l'indexe de Gini (somme des pi(1-pi))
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

	#Choix aléatoire des composantes dans le cas des forêts 
	if foret_aleatoire != -1:
		composante_choisie = np.random.choice(d,foret_aleatoire, replace=False) #on tire p composants aléatoire (avec p = sqrt(d))

	coupe_k = 0
	coupe_s = 0
	
	impurete_min = np.inf
	for i in composante_choisie: #accès à chaque composant x_i de k 
		x_i = X[:,i]
		liste_seuil = get_seuils(X,i)
		for element in liste_seuil: #coupe en 2 à chaque seuil pour trouver la meilleure coupe (impureté minimale)
			Xgauche = x_i <= element
			Xdroite = x_i > element
			#Séparation des calculs en fonction du critère choisi
			if critere == "erreur":

				categorieG,erreurG = categorie_majoritaire(y[Xgauche])
				categorieD,erreurD = categorie_majoritaire(y[Xdroite])
			if critere == "gini":
				erreurG = gini_index(y[Xgauche])
				erreurD = gini_index(y[Xdroite])
			#Calcul de l'impureté avec la formule n1*inpur(fils1)+n2*impur(fils2)
			impurete = len(y[Xgauche]) * erreurG + len(y[Xdroite]) * erreurD
			if impurete < impurete_min: #On garde toujours la coupe avec l'impureté minimale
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
		if self.feuille : # Cas d'une feuille

			return self.etiquette	
		else : # Si la composante est inférieure au seuil on va dans le fils1 sinon dans le fils2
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
	for i in range(B): #On crée B arbres par bootstrap puis on les ajoute à la liste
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


######### Programme principal ###########

# Création des données artificielles
X = np.random.rand(100,2)
y = np.zeros(100, dtype=int)
y[X[:,0] + 0.7*X[:,1] < 0.8] = 1

# Apprentissage d'un arbre... (à compléter)
arbre = Arbre(X,y,0.05,"erreur")

print(str(arbre))


# Affichage du graphique..
plt.plot(X[y==0,0],X[y==0,1], '.b')
plt.plot(X[y==1,0],X[y==1,1], '.r')

# Coloriage d'une grille de points de test
r1 = np.linspace(0,1,40)
Xtest = np.zeros((len(r1)*len(r1),2))
i = 0
for x1 in r1:
	for x2 in r1:
		Xtest[i,:] = [x1, x2]
		i += 1

# à utiliser pour afficher la grille :
ypred = arbre.pred(Xtest)
plt.plot(Xtest[ypred==0,0],Xtest[ypred==0,1], 'oc',alpha=0.2)
plt.plot(Xtest[ypred==1,0],Xtest[ypred==1,1], 'om', alpha=0.2)
plt.title("Partition du plan donnée par un arbre de décision")



### pour Exercice 3... ###

print("==== bagging ====")
B = 100
arbres = bagging(X,y,B,0.05)
ypred = pred_ensemble(arbres, Xtest)
plt.figure()
plt.plot(Xtest[ypred==0,0],Xtest[ypred==0,1], 'oc',alpha=0.2)
plt.plot(Xtest[ypred==1,0],Xtest[ypred==1,1], 'om', alpha=0.2)
plt.title("Bagging")

print("==== foret_aleatoire ====")
arbres = foret_aleatoire(X,y,B,0.05)
ypred = pred_ensemble(arbres, Xtest)
plt.figure()
plt.plot(Xtest[ypred==0,0],Xtest[ypred==0,1], 'oc',alpha=0.2)
plt.plot(Xtest[ypred==1,0],Xtest[ypred==1,1], 'om', alpha=0.2)
plt.title("Forêt aléatoire")



plt.show()



