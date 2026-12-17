import math
def uncertainty(tag):
    if tag in {'drive','motor','electric','power','front','under','external','driver',
               'wire','move','control','visibility','axle','outside','energy','body','attach','hold'}:return .185
    if tag in {'hood','cabin','wheel','door','cool','stop','climate','light','gear','fuel','steer','seat','shift','lock','window','wipe','wash','turn','tire'}:return .055
    if tag in {'running','comfort','doors','driveline','glow','fluid','read','air','rotate','motorized','start'}:return .095
    return .115

def intent(kind,key,topic):
    return dict(tag=key,kind=kind,topic=topic)
def entropy(p):
    p=max(.001,min(.999,p))
    return -p*math.log2(p)-(1-p)*math.log2(1-p)

def distribution(weights):
    total=sum(weights.values())
    return {k:x/total for k,x in weights.items()}
