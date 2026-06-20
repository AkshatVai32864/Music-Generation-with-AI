import glob
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, Activation
from tensorflow.keras.utils import to_categorical

# --- 1. Preprocess the Data (music21) ---
def get_notes():
    notes = []
    # Collects MIDI data from the folder to train the AI model
    for file in glob.glob("midi_songs/*.mid"):
        midi = converter.parse(file)
        print(f"Parsing {file}")
        
        notes_to_parse = None
        try: # File has instrument parts
            s2 = instrument.partitionByInstrument(midi)
            notes_to_parse = s2.parts[0].recurse() 
        except: # File has notes in a flat structure
            notes_to_parse = midi.flat.notes
            
        for element in notes_to_parse:
            if isinstance(element, note.Note):
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                notes.append('.'.join(str(n) for n in element.normalOrder))
    return notes

def prepare_sequences(notes, n_vocab):
    sequence_length = 100
    pitchnames = sorted(set(item for item in notes))
    note_to_int = dict((note, number) for number, note in enumerate(pitchnames))
    
    network_input = []
    network_output = []
    
    for i in range(0, len(notes) - sequence_length, 1):
        sequence_in = notes[i:i + sequence_length]
        sequence_out = notes[i + sequence_length]
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])
        
    n_patterns = len(network_input)
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    network_input = network_input / float(n_vocab)
    network_output = to_categorical(network_output)
    
    return network_input, network_output

# --- 2. Build the Deep Learning Model (LSTM) ---
def create_network(network_input, n_vocab):
    model = Sequential()
    model.add(LSTM(256, input_shape=(network_input.shape[1], network_input.shape[2]), return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(256))
    model.add(Dense(128))
    model.add(Dropout(0.3))
    model.add(Dense(n_vocab))
    model.add(Activation('softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='rmsprop')
    return model

# --- 3. Generate New Music Sequences ---
def generate_notes(model, network_input, pitchnames, n_vocab):
    start = np.random.randint(0, len(network_input)-1)
    int_to_note = dict((number, note) for number, note in enumerate(pitchnames))
    
    pattern = list(network_input[start]) # Ensure pattern is a list
    prediction_output = []
    
    print("Generating music...")
    for note_index in range(100): # Generate 100 notes
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        # Ensure normalization happens against a float
        prediction_input = prediction_input / float(n_vocab) 
        
        prediction = model.predict(prediction_input, verbose=0)
        index = np.argmax(prediction)
        result = int_to_note[index]
        prediction_output.append(result)
        
        pattern.append([index])
        pattern = pattern[1:len(pattern)]
        
    return prediction_output

# --- 4. Convert Sequences to MIDI ---
def create_midi(prediction_output):
    offset = 0
    output_notes = []
    
    for pattern in prediction_output:
        # Pattern is a chord
        if ('.' in pattern) or pattern.isdigit():
            notes_in_chord = pattern.split('.')
            notes = []
            for current_note in notes_in_chord:
                new_note = note.Note(int(current_note))
                new_note.storedInstrument = instrument.Piano()
                notes.append(new_note)
            new_chord = chord.Chord(notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        # Pattern is a single note
        else:
            new_note = note.Note(pattern)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
            
        offset += 0.5 # increase offset so notes don't stack
        
    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp='ai_generated_music.mid')
    print("Saved generated music to 'ai_generated_music.mid'")

if __name__ == '__main__':
    # Execute the workflow
    notes = get_notes()
    if not notes:
        print("Please add .mid files to the 'midi_songs' directory.")
    else:
        n_vocab = len(set(notes))
        pitchnames = sorted(set(item for item in notes))
        
        network_input, network_output = prepare_sequences(notes, n_vocab)
        model = create_network(network_input, n_vocab)
        
        print("Training model... (This may take a while depending on data size)")
        model.fit(network_input, network_output, epochs=10, batch_size=64) # Reduced epochs for testing
        
        prediction_output = generate_notes(model, network_input, pitchnames, n_vocab)
        create_midi(prediction_output)