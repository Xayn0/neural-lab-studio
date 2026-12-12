/**
 * Hand-written English word lists used by the hand-crafted embedding module
 * (see handcraftedEmbeddings.ts). These lists are the reason the Winograd presets behave as
 * they do: "fragile" is listed as an object-property cue and "tripped" as an agent cue.
 * Nothing here is learned from data.
 */

const words = (list: string): ReadonlySet<string> => new Set(list.trim().split(/\s+/));

export const ANIMATE_ENTITIES = words(`
  robot robots agent agents walker human person engineer scientist researcher student teacher
  doctor driver pilot player user cat dog bird child worker assistant controller model models
  network networks backpropagation transformer optimizer algorithm
`);

export const INANIMATE_ENTITIES = words(`
  crate crates box boxes package glass bottle trophy suitcase bag table chair ball object objects
  item tool device sensor joint knee torque force energy gradients gradient error layers layer
  weights matrix vector tensor features feature sequence attention tokens token softmax sqrt dk
  q k v query key value code function data signal loss boundary
`);

export const PRONOUNS = words(`
  it its itself they them their theirs themselves he him his himself she her hers herself this
  that these those which who whom whose you your we us our
`);

/** Predicates that (in this toy lexicon) suggest the referent is an animate agent. */
export const AGENT_PREDICATE_CUES = words(`
  tripped stumbled slipped fell ran walked moved jumped picked lifted carried held pushed pulled
  stabilizes stabilized balanced learn learns learned decided tried failed tired clumsy strong
  smart clever careful awake hungry happy angry afraid need needs needed wanted saw heard built
  designed trained predicted sends send sent computes computed
`);

/** Predicates that (in this toy lexicon) suggest the referent is an inanimate object. */
export const OBJECT_PREDICATE_CUES = words(`
  fragile delicate brittle heavy light broken broke cracked shattered smashed damaged empty full
  hollow solid sharp smooth rough slippery wet dry hot cold warm small large big tiny huge wide
  narrow tall short long expensive cheap valuable precious locked sealed open closed fit fits
  fitted stuck loose tight dense sparse flat curved
`);

export const ACTION_VERBS_AND_OPS = words(`
  picked pick dropped drop tripped trip need needs needed sends send sent stabilizes stabilize
  stabilized learn learns learned modeling compute computes multiply times divided divide
  transpose softmax sqrt attend attends propagate propagates update updates optimize optimizes
  transform transforms encode decode map maps bind binds shift shifts flow flows scale scales
  normalize normalizes
`);

export const AUXILIARY_VERBS = words('is was are were be been being has have had');

export const MODIFIERS = words(`
  heavy fragile deep parallel bipedal backward forward hierarchical visual fast slow local global
  scaled all every many few some more most very quite too error knee neural multi self causal
  strong weak large small delicate broken high low
`);

export const FUNCTION_WORDS = words(`
  the a an of in on at to for by with from through up down into onto over under because since
  while when if then and or but nor yet so as than
`);

export const CLAUSE_BOUNDARIES = words(`
  because since although though while when whereas if but , ; . ! ? :
`);

export const CONCEPT_ANCHORS = words(`
  attention transformer sequence modeling parallel backpropagation gradients gradient error layers
  torque knee joint bipedal robot crate softmax q k v transpose sqrt dk neural networks
  hierarchical visual features entropy causal dot product matrix vector embedding embeddings loss
  optimizer adam sgd
`);

export const PUNCTUATION_PATTERN = /^[.,!?;:()\-+*/=]$/;
