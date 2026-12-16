import numpy as np
import random
from itertools import permutations, combinations, combinations_with_replacement


# parametros
tamanho_cadeia = 220.0
descarte=20
p = 0.67
grupo_tam = 200

#gera cadeia M0 do computador
def gerador_cadeia_M0():
    i = 0
    cadeia_markov = []
    while (i < tamanho_cadeia):
      markov = random.random()
      if (markov < p):
        cadeia_markov+= [1]
      else:
        cadeia_markov+= [-1]
      i+=1
    return cadeia_markov

#gera cadeia M2 do computador
def gerador_cadeia_M2():
  i = 2
  cadeia_markov = [-1,-1]
  while (i < tamanho_cadeia):
    markov = random.random()
    if (cadeia_markov[i-2] == -1 and cadeia_markov[i-1] == -1 and markov < 1):
      cadeia_markov+= [1]
    elif (cadeia_markov[i-2] == -1 and cadeia_markov[i-1] == 1 and markov < 1):
      cadeia_markov+= [1]
    elif (cadeia_markov[i-2] == 1 and cadeia_markov[i-1] == -1 and markov < 0):
      cadeia_markov+= [0]
    elif (cadeia_markov[i-2] == 1 and cadeia_markov[i-1] == 1 and markov < 0.67):
      cadeia_markov+= [1]
    else:
      cadeia_markov+= [-1]
    i+=1
  return cadeia_markov

#descarta os 20 primeiros
def descarta(cadeia):
  cadeia_nova=[]
  cadeia_nova=cadeia[descarte:len(cadeia)]
  return cadeia_nova

def cadeias(p):
	#gera as cadeias
	i=0
	cadeias=[]
	while(i<p):
		cadeias+=[descarta(gerador_cadeia_M0())]
		i+=1
	return cadeias

# combina resultados do grupo
def combina(cadeias):
	i=0
	cadeia_comb=[]
	while(i<len(cadeias[0])):
		j=0
		soma=[]
		
		while(j<len(cadeias)):

			soma+=[cadeias[j][i]]
			j+=1
		mean=mean_response(soma)
		if(mean>0.5):
			cadeia_comb+=[1]
		else:
			cadeia_comb+=[-1]
		i+=1
	return cadeia_comb

def mean_response(cadeia):
  mean = 1/2 + 1/(2*len(cadeia))*sum(cadeia)
  return mean

#Accuracy 
def accuracy_response(cadeia1,cadeia2):
  accuracy = 1/2 + 1/(2*len(cadeia1))*sum(multiplicacao_pos(cadeia1,cadeia2,0))
  return accuracy

def multiplicacao_pos(cadeia1,cadeia2,lag):
  i=0
  multiplicacao = []
  while (i < (len(cadeia1)-lag)):
    multiplicacao+= [cadeia1[i+lag]*cadeia2[i]]
    i+=1
  return multiplicacao

def calcula_par(combina_1):
	i=0
	medias_output=[]
	acuracia_output=[]
	while(i<len(combina_1)):
		comb_1=combina(combina_1[i])
		markov=descarta(gerador_cadeia_M0())
		acuracia_output+=[accuracy_response(markov,comb_1)]
		medias_output+=[mean_response(comb_1)]
		i+=1
	return medias_output,acuracia_output

def main():
	output_file = open('saida_simulacao1' + '.csv', 'w', newline='')
	output_file.write('seq')
	output_file.write(' \t')
	output_file.write('tam')
	output_file.write(' \t')
	output_file.write('proporcao')
	output_file.write(' \t')
	output_file.write('acuracia')
	output_file.write(' \t')
	output_file.write('\n')
	i=0
	quant=20
	while(i<quant):
		tam=1
		# combinatoria das cadeias
		while(tam<=grupo_tam):
			if(i<(quant/2)):
				markov=descarta(gerador_cadeia_M0())
			else:
				markov=descarta(gerador_cadeia_M2())
			cadeias_1=cadeias(tam)
			combina_1=combina(cadeias_1)
			proporcao=mean_response(combina_1)
			acuracia=accuracy_response(markov,combina_1)

			if(i<11):
				output_file.write(str('M0'))
				output_file.write(' \t')
			else:
				output_file.write(str('M2'))
				output_file.write(' \t')
			output_file.write(str(tam))
			output_file.write(' \t')
			output_file.write(str(proporcao))
			output_file.write(' \t')
			output_file.write(str(acuracia))
			output_file.write(' \t')
			output_file.write('\n')
			tam+=2
		i+=1
	output_file.close()
		
main()
