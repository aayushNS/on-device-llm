import 'dart:async';
import 'dart:developer';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:llama_cpp_dart/llama_cpp_dart.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

void main() {
  runApp(const TabletLlmApp());
}

class TabletLlmApp extends StatelessWidget {
  const TabletLlmApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'NSD-ET1095A-on-device-LLM',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
      ),
      home: const ChatHomePage(),
    );
  }
}

class ChatHomePage extends StatefulWidget {
  const ChatHomePage({super.key});

  @override
  State<ChatHomePage> createState() => _ChatHomePageState();
}

class _ChatHomePageState extends State<ChatHomePage> {
  final List<String> _lines = [];
  final TextEditingController _promptController = TextEditingController();
  final ScrollController _scrollController = ScrollController();

  LlamaParent? _llama;
  StreamSubscription<String>? _tokenSub;
  StreamSubscription<CompletionEvent>? _completionSub;

  String? _modelPath;
  String _status = 'Choose a GGUF model to load.';
  bool _loading = false;
  bool _ready = false;
  bool _generating = false;

  final StringBuffer _currentResponse = StringBuffer();
  final List<Map<String, String>> _history = [];

  String? _lastUser;
  bool _shouldStopGeneration = false;

  @override
  void dispose() {
    _promptController.dispose();
    _scrollController.dispose();
    _tokenSub?.cancel();
    _completionSub?.cancel();
    _llama?.dispose();
    super.dispose();
  }

  // =========================
  // PICK MODEL
  // =========================

  Future<void> _pickModel() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['gguf'],
    );
    if (result == null || result.files.isEmpty) return;

    final picked = result.files.first;
    final dir = await getApplicationDocumentsDirectory();
    final dest = File(p.join(dir.path, picked.name));

    if (picked.path != null) {
      await File(picked.path!).copy(dest.path);
    } else if (picked.bytes != null) {
      await dest.writeAsBytes(picked.bytes!);
    }

    setState(() {
      _modelPath = dest.path;
      _status = 'Model selected: ${p.basename(dest.path)}';
    });
  }

  // =========================
  // LOAD MODEL
  // =========================

  Future<void> _loadModel() async {
    if (_modelPath == null || _loading) return;

    setState(() {
      _loading = true;
      _status = 'Loading model...';
    });

    final contextParams = ContextParams()
      ..nCtx = 2048
      ..nPredict = 256
      ..nBatch = 128
      ..nUbatch = 32;

    final samplerParams = SamplerParams()
      ..temp = 0.6
      ..topK = 40
      ..topP = 0.9
      ..penaltyRepeat = 1.15;

    final modelParams = ModelParams()
      ..mainGpu = -1
      ..nGpuLayers = 0
      ..useMemorymap = true
      ..useMemoryLock = false;

    final load = LlamaLoad(
      path: _modelPath!,
      modelParams: modelParams,
      contextParams: contextParams,
      samplingParams: samplerParams,
      verbose: true,
    );

    final parent = LlamaParent(load);

    try {
      await parent.init();

      _tokenSub?.cancel();
      _completionSub?.cancel();

      _tokenSub = parent.stream.listen((token) {
        // 🔑 HARD STOP if model tries to switch roles
        if (token.contains('<|user|>') || token.contains('<|system|>')) {
          _shouldStopGeneration = true;
          return;
        }

        if (_shouldStopGeneration) return;

        _currentResponse.write(token);
        setState(() {});
        _scrollToBottom();
      });

      _completionSub = parent.completions.listen((event) {
        if (event.success) {
          final text = _currentResponse.toString().trim();
          _lines.add('Assistant: $text');

          _history.add({
            'user': _lastUser ?? '',
            'assistant': text,
          });

          if (_history.length > 6) _history.removeAt(0);
        } else {
          _lines.add('Error: ${event.errorDetails}');
        }

        _currentResponse.clear();
        _shouldStopGeneration = false;

        setState(() => _generating = false);
      });

      _llama?.dispose();
      _llama = parent;

      setState(() {
        _ready = true;
        _status = 'Model ready.';
        _history.clear();
      });
    } catch (e, st) {
      log('$e\n$st');
      setState(() => _status = 'Failed to load model');
    } finally {
      setState(() => _loading = false);
    }
  }

  // =========================
  // CHAT PROMPT (ChatML)
  // =========================

  String _buildChatPrompt(String user) {
    final b = StringBuffer();

    b.writeln('<|system|>');
    b.writeln('You are a helpful assistant.');

    for (final turn in _history) {
      b.writeln('<|user|>');
      b.writeln(turn['user']);
      b.writeln('<|assistant|>');
      b.writeln(turn['assistant']);
    }

    b.writeln('<|user|>');
    b.writeln(user);
    b.writeln('<|assistant|>');

    return b.toString();
  }

  // =========================
  // SEND PROMPT
  // =========================

  Future<void> _sendPrompt() async {
    final input = _promptController.text.trim();
    if (input.isEmpty || !_ready || _generating || _llama == null) return;

    setState(() {
      _generating = true;
      _lastUser = input;
      _lines.add('You: $input');
      _promptController.clear();
      _currentResponse.clear();
      _shouldStopGeneration = false;
    });

    final prompt = _buildChatPrompt(input);
    await _llama!.sendPrompt(prompt);
  }

  // =========================
  // UI
  // =========================

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.jumpTo(
          _scrollController.position.maxScrollExtent,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('NSD-ET1095A-on-device-LLM'),
        actions: [
          if (_ready)
            IconButton(
              icon: const Icon(Icons.clear),
              onPressed: () {
                setState(() {
                  _lines.clear();
                  _history.clear();
                });
              },
            ),
        ],
      ),
      body: Column(
        children: [
          ListTile(
            title: Text(_status),
            subtitle: Text(_modelPath ?? 'No model selected'),
            trailing: ElevatedButton(
              onPressed: _pickModel,
              child: const Text('Pick GGUF'),
            ),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: ElevatedButton(
              onPressed: _loading ? null : _loadModel,
              child: _loading
                  ? const CircularProgressIndicator()
                  : const Text('Load model'),
            ),
          ),
          const Divider(),
          Expanded(
            child: ListView(
              controller: _scrollController,
              padding: const EdgeInsets.all(16),
              children: [
                for (final line in _lines)
                  Padding(
                    padding: const EdgeInsets.symmetric(vertical: 4),
                    child: Text(line),
                  ),
                if (_currentResponse.isNotEmpty)
                  Text('Assistant: ${_currentResponse.toString()}'),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _promptController,
                    enabled: _ready && !_generating,
                    decoration: const InputDecoration(
                      hintText: 'Enter prompt...',
                      border: OutlineInputBorder(),
                    ),
                    onSubmitted: (_) => _sendPrompt(),
                  ),
                ),
                const SizedBox(width: 12),
                ElevatedButton(
                  onPressed: _ready && !_generating ? _sendPrompt : null,
                  child: const Text('Send'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
