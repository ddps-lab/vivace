class BotoCoreError(Exception):
    pass


class IncompleteReadError(BotoCoreError):
    def __init__(self, actual_bytes=None, expected_bytes=None): super().__init__(f'{actual_bytes} read, but total bytes expected is {expected_bytes}.')


class ClientError(Exception):
    def __init__(self, error_response, operation_name):
        e = error_response.get('Error', {}); super().__init__(f"An error occurred ({e.get('Code', 'Unknown')}) when calling the {operation_name} operation: {e.get('Message', 'Unknown')}")
        self.response, self.operation_name = error_response, operation_name

    def __reduce__(self): return self.__class__, (self.response, self.operation_name)
